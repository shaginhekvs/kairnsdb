# tests/ — Verification, Regression & Coverage Suite

## Test Targets
- `tests/test_sqlite_ltap.cpp`: Core C++20 unit & integration suite covering `MemoryPool`/`BumpArena`/`EpochManager` (EBR), BitPacking, 3-tier dynamic typing, savepoint/statement rollbacks, semantic lowering regressions, live `dlopen` swaps across DuckDB and DataFusion, NUL-terminated text safety, `VACUUM` invalidation, and Metal/NEON equivalence.
- `tests/test_tpch_sf1.py`: Full 22-query TPC-H SF=1 (6.0M `lineitem` rows) differential parity test across DataFusion Substrait, DuckDB Arrow, and Stock SQLite WAL.
- `tests/fuzz/`: Grammar-based SQLite SQL fuzzer + SQLancer TLP/NoREC differential oracles (see `tests/fuzz/AGENTS.md`).

## Contributor Rules
1. **Every bug fix needs a permanent regression test** in `tests/test_sqlite_ltap.cpp` (or `tests/fuzz/` for grammar/semantic bugs).
2. **Never rely on `assert()` for side effects** — Release builds compile with `-DNDEBUG`. Use `CHECK(...)` / explicit non-zero returns in test and benchmark binaries.
3. **Zero silent divergences**: Every differential test must assert both value equality and SQLite storage-class (`INTEGER`/`REAL`/`TEXT`/`NULL`) parity.
4. **Coverage gate**: Maintain ≥90% `llvm-cov` line coverage across `include/` + `src/` and `plugins/micro_simd/`.

## Commands
```bash
make test      # Core C++ suite + KairnSDB-Micro 200-query oracle
make test-sf1  # 22-query TPC-H SF=1 parity check
make fuzz      # Grammar fuzzer + SQLancer TLP/NoREC
make coverage  # llvm-cov line/function coverage reports
```
