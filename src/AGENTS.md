# src/ — Core C++20 Implementation (Plane 1 + Frontend Shim)

## Modularity
- `src/storage/ltap_storage.cpp` — Plane 1 LTAP storage: async Log Applier (`QOS_CLASS_UTILITY`), L0 16 KB-aligned Arrow deltas, MVCC watermark `DeleteVector`, L1 Frame-of-Reference BitPacking, 3-tier dynamic-typing soundness (`resolve_static_type`), EBR Manifest publication, and zero-copy `ArrowArrayStream` export.
- `src/compiler/ltap_router.cpp` — Fail-closed SQL cost & safety router (enforces non-SELECT, dirty-txn, external-writer, `WITHOUT ROWID`, unsupported SQLite constructs, 5-bit homogeneity masks, and row-count threshold).
- `src/shim/ltap_shim.cpp` — Shimmed `sqlite3` connection & statement lifecycle (`LtapConnection`, `LtapStmt`), savepoint/statement rollback stack (`TxnDeltaBuffer`), post-WAL `sqlite3_wal_hook` publish, bounded `PASSIVE` checkpointer, NUL-terminated text scratch arena, and `dlopen` plugin loader.

## Local Rules
1. **Fail-Closed Default**: Whenever type safety, snapshot freshness, or SQL equivalence is uncertain, route to stock SQLite—never return a silently wrong result.
2. **MVCC Delete Vector Invariant**: `DeltaOp::kUpdate` must supersede versions strictly `< batch.lsn` so the newly inserted row at `batch.lsn` remains visible during `compact_now()`.
3. **LSN Monotonicity**: `ingest_initial_rows` must always advance `next_lsn_` strictly past the ingested `lsn`.
4. **Verification**: Run `make test` and `make coverage` after any edit; maintain ≥90% line coverage on `ltap_storage.cpp` and `ltap_router.cpp`.
