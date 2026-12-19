# bench/ — Reproducible Benchmark Harnesses & Verified Results

## Scripts & Binaries
- `bench/engine-bakeoff/run_bakeoff.py`: 34-query Substrait SQL coverage & latency bakeoff (22 TPC-H SF=0.25 + 12 edge queries) across DataFusion, DuckDB Arrow, Arrow Acero, DuckDB `sqlite_scanner`, and Stock SQLite WAL.
- `bench/run_full_benchmarks.py`: 200-query differential oracle + 0..8 stream HTAP concurrency sweep + pure-OLTP write-capture ablation → `bench/full_bench_results.json`.
- `bench/bench_native_hardware.cpp`: Apple Metal UMA zero-copy vs. ARM NEON SIMD scan sweep (100K–32M rows) + multi-threaded `BumpArena` vs. `malloc` (1–8 threads) → `bench/hardware_results.json`.
- `bench/bench_kairn_pareto.cpp` & `bench/run_pareto_tiers.py`: 200-query `Kairn-Micro` differential oracle + 4-tier 3-axis Pareto evaluation (stripped binary size, cold `dlopen`, peak RSS, speedup) → `bench/pareto_micro_results.json`, `bench/pareto_tiers_results.json`.

## Rules
- Never commit `.venv/`, generated Parquet/SQLite datasets (`data_sf*/`), or downloaded DuckDB extensions (`duckdb_ext/`).
- Keep verified JSON outputs and `*_coverage_report.txt` committed so `paper/scripts/generate_figures.py` and `paper/claims.json` remain 100% reproducible.
