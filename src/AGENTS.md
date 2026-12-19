# src/ — Core C++20 Implementation (Plane 1 + Frontend Shim)

## Where to Make Changes
- `src/storage/ltap_storage.cpp` — Plane 1 LTAP storage: async Log Applier, page-aligned L0 Arrow deltas, MVCC watermark `DeleteVector`, L1 Frame-of-Reference BitPacking, 3-tier dynamic-typing checks (`resolve_static_type`), EBR Manifest publication, and zero-copy `ArrowArrayStream` export.
- `src/compiler/ltap_router.cpp` — Fail-closed SQL cost & safety router plus `rewrite_sqlite_semantics()` (lowers SQLite-specific `NULLS FIRST/LAST`, ASCII `LIKE`, div-by-zero `NULLIF`, and `SUBSTR` semantics).
- `src/shim/ltap_shim.cpp` — Shimmed `sqlite3` connection & statement lifecycle (`LtapConnection`, `LtapStmt`), savepoint/statement rollback stack (`TxnDeltaBuffer`), post-WAL `sqlite3_wal_hook` publish, bounded `PASSIVE` checkpointer, NUL-terminated text scratch arena, and `dlopen` plugin loader.

## Contribution Rules & Invariants
1. **Fail-Closed Default**: Whenever type safety, snapshot freshness, or SQLite equivalence is uncertain, route to stock SQLite — never return a silently wrong result.
2. **Keep Core Portable**: Never put engine-specific `#ifdef`s in `src/`. Guard OS-specific optimizations (e.g., macOS `QOS_CLASS_UTILITY`, Linux `SCHED_BATCH`) cleanly with portable fallbacks.
3. **MVCC Delete Vector Invariant**: `DeltaOp::kUpdate` must supersede versions strictly `< batch.lsn` so newly inserted rows at `batch.lsn` stay visible during `compact_now()`.
4. **LSN Monotonicity**: `ingest_initial_rows` must always advance `next_lsn_` strictly past the ingested `lsn`.
5. **Semantic Rewrites**: Any new SQLite semantic lowering in `ltap_router.cpp` must include a unit test in `tests/test_sqlite_ltap.cpp` and pass `make fuzz` with 0 silent divergences.

## Verification
Run `make test` and `make coverage` after any change; maintain ≥90% line coverage across `include/` + `src/`.
