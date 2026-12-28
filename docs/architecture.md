# KairnsDB Architecture

KairnsDB enforces a **Strict Two-Plane Separation** behind SQLite's standard C statement-preparation API (`sqlite3_prepare_v2`/`v3`). SQLite's B-tree and Write-Ahead Log (WAL) remain untouched for OLTP, while analytical queries run lock-free over decoupled columnar snapshots.

![KairnsDB Two-Plane Architecture](assets/fig_architecture.png)

## Why Not a SQLite Virtual Table (`xBestIndex`)?

SQLite's loadable virtual table API (`sqlite3_create_module`) uses `xBestIndex` to negotiate single-table filter predicates and scan costs. It **cannot** push down multi-table joins or `GROUP BY` aggregations—trapping analytical queries inside SQLite's row-at-a-time Virtual Database Engine (VDBE). Intercepting at `sqlite3_prepare_v2`/`v3` lets KairnsDB route full analytical query trees to vectorized Plane 2 engines while preserving 100% SQLite SQL compatibility via fail-closed fallback.

## Plane 1: Shared LTAP Storage, Allocator & EBR

1. **Savepoint-Safe Post-WAL CDC**:
   - Captures row deltas via `sqlite3_preupdate_hook` into a per-connection staging arena tagged with a savepoint stack and statement sequence numbers (discarding rolled-back `SAVEPOINT`/`ROLLBACK TO` and `ON CONFLICT ABORT` deltas).
   - Publishes committed batches strictly from `sqlite3_wal_hook` *after* WAL append—preventing aborted transactions from ever becoming visible.
   - Disables automatic checkpointing (`sqlite3_wal_autocheckpoint(db, 0)`) and drives bounded `PASSIVE` checkpoints strictly up to Plane 1's durable LSN.
2. **Columnar L0/L1 Storage & MVCC**:
   - **L0 Deltas**: Page-aligned Apache Arrow batches (4 KB on Linux/Windows; optional 16 KB on Apple Silicon for zero-copy Metal UMA) plus snapshot-specific `DeleteVector`s.
   - **L1 Base Segments**: Compacted on a low-priority background thread (Linux `SCHED_BATCH`/`nice`, Windows `THREAD_PRIORITY_BELOW_NORMAL`, or macOS `QOS_CLASS_UTILITY`) using Frame-of-Reference BitPacking.
3. **Two-Tier Isolated Allocator**:
   - **Tier 1 (`BumpArena`)**: Per-thread 2 MB slabs with $O(1)$ bulk `reset()` — **5.5×–7.9×** faster than system `malloc`/`free`.
   - **Tier 2 (`EpochManager`)**: Explicit epoch guards defer reclamation until all guards at or before the retirement epoch leave.

## Plane 2: Modular `OlapEngineVTable` C-ABI

Plane 2 loads analytical backends dynamically via `dlopen` (`sqlite_ltap_plugin_init`), exchanging Substrait plans and zero-copy Apache Arrow streams (`ArrowArrayStream`) from an immutable `SnapshotToken`:

- **Rust DataFusion** (Primary native Substrait backend, 34/34 coverage, 13.5 MB `release-lite`).
- **C++ DuckDB 2.0** (Zero-copy Arrow replacement scan `kairn_arrow_scan` with `projection_pushdown` — **26.08×** faster than row-by-row appender ingestion).
- **KairnsDB-Micro** (87 KB dependency-free C++20 SIMD SPJGA micro-engine for edge/embedded targets).
- **Optional Accelerators (GPU / NPU)**: Native Apple Metal UMA peer plugin included; the same C-ABI bridges SQLite to CUDA, Vulkan, or NPU/AI-accelerator plugins (CoreML, ONNX NPU) with zero changes to `src/`.

## 3-Tier Dynamic Typing & Fail-Closed Soundness

SQLite uses manifest (dynamic) typing, whereas Arrow/Substrait require static schemas. Plane 1 maintains a per-column, per-segment **5-bit storage-class homogeneity mask** (`NULL|INT|REAL|TEXT|BLOB`) and min/max zone maps:

1. **Tier 1 (`STRICT` Tables)**: Direct static Arrow mapping.
2. **Tier 2 (Homogeneous Non-`STRICT`)**: Static compilation if non-`NULL` mask popcount ≤ 1; mixed `INT+REAL` promotes to `fp64` only when zone maps prove $|x| < 2^{53}$.
3. **Tier 3 (Incompatible Mixed Types)**: Instant fail-closed fallback to Stock SQLite. `NaN` normalizes to `NULL` at ingestion.

### Snapshot and cursor lifetime

Each analytical execution retains one manifest. Its table opens share the same
row versions even across commits and compaction. Open a separate stream for
each independent scan. The first thread calling `get_next` owns that cursor.
A different consumer receives an error, which must abort the query. Stop all
callbacks before releasing the stream. Release each returned Arrow batch
separately. Direct store opens require the current LSN and reject stale requests.

Only main tables enter the shared store. If a connection has a temporary
table or view that shadows a referenced name, the shim uses SQLite for that
query. It checks at preparation and again at execution, including after a sync.

Initial synchronization uses SQLite 3.37+ table metadata and an unshadowed
`rowid`, `_rowid_` or `oid` alias. Tables hiding all three aliases and
`WITHOUT ROWID` tables remain on SQLite, even when they declare a primary key.

### Capturing SQLite writes

WAL capture preserves the SQLite storage class of NUMERIC and DECIMAL
values. Only REAL affinity requires restoring integral on-disk values to
floating point. Tables without a compatible Arrow layout stay on SQLite.
Compaction skips those tables to preserve their original type and range
checks until a fresh synchronization.

Use the connection's `exec` or prepared statements for writes and transaction
control. The shim copies row images with SQLite's optional pre-update API,
tracks savepoints and publishes one batch after the main database WAL commit.
It folds repeated changes to the same rowid into one final image. Uncommitted
transactions and stale snapshots use SQLite. Missing hooks, unsupported
changes or ambiguous partial failures invalidate the analytical copy.
Re-run `sync_existing_tables()` on an idle connection to rebuild it. Direct
writes through `raw_db()` and replacing SQLite callbacks bypass this contract.

### Physical deletion positions

The applier resolves each superseded rowid to its current segment and row
using a private index under the manifest lock. It sorts the positions in each
affected segment and merges them with its immutable list. A new version of
that rowid gets a fresh position. Each cursor skips its own snapshot's gaps,
so an unchanged segment produces a single zero-copy batch. Alternating
deletions can still produce one batch per surviving row until compaction.
Compaction remaps live positions and starts with empty deletion lists.

### Reclamation and memory limits

Acquiring a manifest briefly takes the publication lock. A statement pins that
specific manifest until its stream finishes, resets or closes. A slow query
does not keep every subsequent manifest alive. A returned batch retains its
segment and memory pool even if the originating stream or store closes.
Explicit epoch guards additionally protect all retirements at or after their
epoch. The last guard drains eligible retirements without another commit.

The storage pool accounts for aligned column buffers, live index nodes and
buckets, and retained deletion lists and their map storage. It does not bound
the process heap or transient staging allocations. An allocation failure
during replay invalidates the analytical cache. A failed compaction leaves
the previous table readable.
