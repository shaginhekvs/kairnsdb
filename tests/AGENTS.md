# tests/ — Verification & Coverage Suite

## Scope
- `tests/test_sqlite_ltap.cpp`: End-to-end C++20 test binary (10,325 assertions) covering:
  - `MemoryPool` hard caps, 16 KB alignment, spill threshold, and `BumpArena` $O(1)$ reset.
  - `EpochManager` (EBR) pinned-reader safety and deferred reclamation.
  - Frame-of-Reference BitPacking encode/decode roundtrip (including constant columns).
  - 3-tier dynamic-typing soundness (`STRICT`, homogeneous, `INT+REAL`, mid-flight `TEXT`-into-`INT` poison fallback, `NaN -> NULL`).
  - Savepoint (`SAVEPOINT`/`ROLLBACK TO`) and statement-level rollback delta truncation.
  - Live `dlopen` swap across `libltap_duckdb.dylib` and `libltap_datafusion.dylib` with differential Stock SQLite verification, NUL-terminated text checks, bind-type-drift fallback, and `VACUUM` invalidation.
  - Verified 16 KB zero-copy Apple Metal UMA (`zero_copy=1`) vs. ARM NEON equivalence.

## Commands
- `make test` — Runs `test_sqlite_ltap` and the 200-query `bench_kairn_pareto` differential oracle.
- `make test-sf1` — Runs `tests/test_tpch_sf1.py` (all 22 TPC-H SF=1 queries, 6.0M `lineitem` rows).
- `make fuzz` — Runs `tests/fuzz/sqlite_fuzzer.py` (6,000-query SQLite grammar fuzzer + SQLancer TLP/NoREC).
- `make coverage` — Runs AppleClang `llvm-cov` reports for `include/`, `src/`, and `plugins/micro_simd/`.
