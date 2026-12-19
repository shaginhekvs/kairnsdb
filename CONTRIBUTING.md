# Contributing to KairnSDB

Thank you for contributing to **KairnSDB**! Because KairnSDB is a hybrid transactional/analytical database engine with strict correctness and performance guarantees, all contributions must preserve the two-plane boundary and pass our verification gates.

## Adding a New Plane 2 Execution Plugin

1. Create a new folder under `plugins/<your_engine>/` with its own `AGENTS.md`.
2. Include `include/sqlite_olap_plugin.h` and `include/arrow_c_data.h` (pure C headers—C, C++, Rust, or Zig are all supported).
3. Export the single C symbol:
   ```c
   int sqlite_ltap_plugin_init(const char* config_json,
                               void** out_engine,
                               OlapEngineVTable* out_vtable);
   ```
4. Implement `get_capabilities`, `compile_substrait` (and/or `compile_sql`), `execute`, `cancel`, `destroy_plan`, `free_error`, and `destroy_engine`.
5. **Fail-Closed Rule**: If your plugin does not support a SQL operator, collation, or Substrait extension URI, return a non-zero status from `compile_*` so KairnSDB's router falls back cleanly to SQLite or another tier.

## Mandatory Pre-PR Verification Gates

Before opening a pull request:
1. **Unit & Dual-Plugin Tests**: `make test` must pass with 0 failures.
2. **Differential Oracle**: Zero silent divergences on the 200-query randomized SPJGA differential oracle against Stock SQLite (`bench/bench_kairn_pareto`).
3. **Code Coverage**: `make coverage` must maintain ≥85% core line coverage and ≥90% line coverage on `kairn_micro_plugin.cpp` and router/storage modules.
4. **Concurrency / Recovery Changes**: If modifying WAL checkpointing, Manifest publication, or EBR reclamation, update `tla/SqliteLtapSI.tla` and verify 0 errors with TLC.
5. **Paper & Benchmarks**: Never fabricate or hand-edit benchmark numbers in `paper/main.tex`; regenerate from raw JSON logs via `paper/scripts/generate_figures.py` and reconcile `paper/claims.json`.
