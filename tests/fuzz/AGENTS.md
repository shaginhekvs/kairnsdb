# tests/fuzz/ — Grammar-Based SQLite SQL Fuzzer & Differential Oracle

## Scope
- `sqlite_fuzzer.py`: Generates and executes 5,000+ randomized queries across 16 SQLite SQL grammar categories plus SQLancer TLP (Ternary Logic Partitioning) and NoREC (Non-Optimizing Reference Engine Construction) oracles.
- Compares Stock SQLite WAL against Kairn's Plane 2 Substrait engine (DataFusion + DuckDB) and Kairn-Hybrid fail-closed router, asserting exact value and storage-class parity (`INTEGER`/`FLOAT`/`TEXT`/`NULL`).

## Running
```bash
bench/engine-bakeoff/.venv/bin/python tests/fuzz/sqlite_fuzzer.py
```
Outputs verified coverage and zero-divergence stats to `bench/fuzz_coverage_results.json`.
