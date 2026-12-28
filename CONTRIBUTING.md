# Contributing to KairnsDB

Thank you for contributing to **KairnsDB**! Because KairnsDB is a hybrid transactional/analytical database engine with strict correctness and performance guarantees, all contributions must preserve the two-plane boundary and pass our verification gates.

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
5. **Fail-Closed Rule**: If your plugin does not support a SQL operator, collation, or Substrait extension URI, return a non-zero status from `compile_*` so KairnsDB's router falls back cleanly to SQLite or another tier.

## Mandatory Pre-PR Verification Gates

Before opening a pull request:
1. **Unit & Dual-Plugin Tests**: `make test` must pass with 0 failures.
2. **Differential Oracle**: Zero silent divergences on the 200-query randomized SPJGA differential oracle against Stock SQLite (`bench/bench_kairn_pareto`).
3. **Code Coverage**: `make coverage` must maintain ≥85% core line coverage and ≥90% line coverage on `kairn_micro_plugin.cpp` and router/storage modules.
4. **Concurrency / Recovery Changes**: If modifying WAL checkpointing, Manifest publication, or EBR reclamation, update `tla/SqliteLtapSI.tla` and verify 0 errors with TLC.
5. **Paper & Benchmarks**: Never fabricate or hand-edit benchmark numbers in `paper/main.tex`; regenerate from raw JSON logs via `paper/scripts/generate_figures.py` and reconcile `paper/claims.json`.

### Reproducing native regressions

Run `make test-regressions` for a focused check of WAL writes and rollback,
row visibility, pinned readers, compaction, resync and temporary tables.
These tests also run under `make test`. The focused command skips the Metal
benchmark and the 200-query oracle but uses the same macOS build dependencies.

The native tests load Micro and DuckDB. To include DataFusion, build it with
`make datafusion-lite` or `make datafusion`, or set `LTAP_DATAFUSION_PLUGIN`
to a built dylib. An explicit path must exist. The default-routing test checks
the execution path, result values and SQLite storage classes against SQLite on
the same database. DuckDB and DataFusion also check that `COUNT(DISTINCT x)`
distinguishes 2⁵³ and 2⁵³ + 1. Micro still has [issue #8](https://github.com/shaginhekvs/kairnsdb/issues/8)
for that aggregate.

Without SQLite's pre-update API, the test expects SQLite fallback after a
write. In this configuration it reloads DataFusion before resync because
its previous context can reuse stale tables when the manifest address and
LSN repeat. With capture enabled the test keeps the same plugin throughout.

### Running the SQL fuzzer

`make fuzz` exercises a Python model of routing. It uses
`bench/engine-bakeoff/.venv/bin/python` if available, otherwise `python3`.
To run it in a separate environment from the repository root, use

```sh
python3 -m venv build/fuzz-venv
build/fuzz-venv/bin/python -m pip install datafusion==50.1.0 duckdb==1.4.5 pyarrow==21.0.0
make fuzz FUZZ_PYTHON=build/fuzz-venv/bin/python
```

The report goes to `build/fuzz_coverage_results.json`. A result mismatch,
incomplete SQLancer trial or failed savepoint check makes the command fail.
