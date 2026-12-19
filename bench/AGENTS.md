# bench/ — Reproducible Benchmark Harnesses & Verified Results

## Benchmark Suites
- `bench/engine-bakeoff/run_bakeoff.py`: 34-query Substrait SQL coverage & latency bakeoff (TPC-H SF=0.25 + edge queries) across DataFusion, DuckDB Arrow, Arrow Acero, DuckDB `sqlite_scanner`, and Stock SQLite WAL.
- `bench/run_full_benchmarks.py`: Differential oracle + 0–8 stream HTAP concurrency sweep + pure-OLTP write-capture ablation → `bench/full_bench_results.json`.
- `bench/bench_ch_benchmark.py`: Mixed TPC-C OLTP + 10-query CH-benCHmark OLAP concurrency sweep → `bench/ch_benchmark_results.json`.
- `bench/bench_nsys_trace.py`: Synthetic exact-schema NVIDIA Nsight Systems (`nsys`) GPU trace case study → `bench/nsys_trace_results.json`.
- `bench/bench_native_hardware.cpp`: ARM NEON vs. per-call & persistent Metal UMA (FP32, exact INT64 decimal, 64-bucket radix `GROUP BY`) + multi-threaded `BumpArena` vs. `malloc` → `bench/hardware_results.json`.
- `bench/bench_duckdb_zerocopy.cpp`: DuckDB C Appender vs. zero-copy Arrow replacement scan (`kairn_arrow_scan`) A/B benchmark → `bench/duckdb_zerocopy_results.json`.
- `bench/bench_kairn_pareto.cpp` & `bench/run_pareto_tiers.py`: 4-tier embedded/Raspberry Pi Pareto frontier (binary size, cold `dlopen`, peak RSS, speedup) → `bench/pareto_*.json`.

## Contributor Rules
1. **Reproducibility**: Every benchmark must emit deterministic JSON with hardware metadata, warmups, and median/tail stats, and verify exact query output parity against Stock SQLite.
2. **Never commit transient artifacts**: Keep `.venv/`, generated datasets (`data_sf*/`, `/tmp/*.db`), and downloaded extensions gitignored.
3. **Paper provenance**: Commit verified JSON outputs and `*_coverage_report.txt` so `paper/scripts/generate_figures.py` and `paper/claims.json` remain reproducible.
