# Downstream Python Benchmarks

These benchmarks compare Python’s `sqlite3` with the public KairnsDB Python API on separate WAL-mode copies of each SQLite database. All runs used CPU execution on an Apple M1 Pro with 16 GB RAM, with no concurrent writers. Query times are medians of ten warmed `execute().fetchall()` runs and exclude connection startup.

| Workload | SQLite | KairnsDB + DataFusion | KairnsDB + DuckDB |
| --- | ---: | ---: | ---: |
| Real Nsight Systems H100 kernel summary, 234,238 events | 240.8 ms | 239.9 ms, SQLite fallback | 16.9 ms |
| Same H100 summary with mixed-case identifier quoted | 252.1 ms | 28.2 ms | 18.4 ms |
| Synthetic Nsight Systems kernel summary, 5 million events | 3,407.9 ms | 3,466.6 ms, SQLite fallback | 29.5 ms |
| Datasette power plants, capacity grouped by fuel, 33,643 rows | 10.23 ms | 2.02 ms | 1.81 ms |
| Datasette power plants, indexed country filter and fuel counts | 2.52 ms | 1.76 ms | 1.80 ms |
| Dogsheep author activity, 24 items | 0.022 ms | Startup error | 0.031 ms, SQLite fallback |
| Recorder 30-day energy rollup, synthetic hourly data for 128 sensors | 28.12 ms | 3.92 ms | 4.29 ms |
| Same Recorder rollup with bound dates | 28.54 ms | 28.37 ms, SQLite fallback | 28.76 ms, SQLite fallback |

## What the workloads show

- **Nsight Systems.** All 112 result rows matched exactly on the real H100 capture. The replay computes six columns of the NVIDIA kernel summary. The DuckDB connection took 5.77 s to open and build its snapshot. Unquoted `demangledName` sent this query to SQLite under DataFusion. Quoting the identifier accelerated the query and preserved the results. [Public H100 capture](https://huggingface.co/datasets/rich7421/fastvideo-wan-h100-sp1-nsys) · [NVIDIA report documentation](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
- **Datasette and sqlite-utils.** Fuel counts matched exactly, and floating-point capacity totals matched within the benchmark tolerance. The indexed country filter had less room for acceleration. The DuckDB connection took 225 ms to open and load the export. [Global Power Plant Database SQLite export](https://static.simonwillison.net/static/2023/global-power-plants.db)
- **Dogsheep.** DataFusion failed during default table discovery on the export, which has an empty `users` table. Opening with `tables=["items"]` worked for both backends. Both used SQLite for the 24-item report and exactly matched its results. [Dogsheep importer](https://github.com/dogsheep/hacker-news-to-sqlite) · [Exported public discussion](https://news.ycombinator.com/item?id=30801575)
- **Home Assistant Recorder.** Both backends matched the SQLite results on 1,121,280 generated hourly readings, using the Recorder statistics columns and indexes relevant to the query. Connection startup took 1.86–1.98 s. Bound parameters sent the same query to SQLite. The fixture covers historical queries on a database copy. [Recorder schema](https://contributors.home-assistant.io/data/reference/database-schema/)

## Reproduce

From the repository root, install the Python benchmark dependencies into a Python 3.12 environment. The recorded runs use SQLite 3.55.0, DataFusion 55.0.0, DuckDB 2.0.1, and PyArrow 26.0.1.

```bash
python -m pip install 'datafusion==55.0.0' 'duckdb==2.0.1' 'pyarrow==26.0.1' numpy

curl -fL https://huggingface.co/datasets/rich7421/fastvideo-wan-h100-sp1-nsys/resolve/main/profiles/perf_h100_sp1.sqlite -o perf_h100_sp1.sqlite
curl -fL https://static.simonwillison.net/static/2023/global-power-plants.db -o global-power-plants.db

python -m pip install 'hacker-news-to-sqlite==0.4'
hacker-news-to-sqlite trees dogsheep-sqlite-thread.db 30801575

PYTHONPATH=python python bench/bench_downstream_workloads.py \
  --nsys perf_h100_sp1.sqlite --nsys-quote-identifiers \
  --datasette global-power-plants.db \
  --dogsheep dogsheep-sqlite-thread.db --dogsheep-items-only \
  --output downstream-results.json
```

The harness generates the Recorder fixture by default. Pass `--recorder` and `--recorder-start` with a database copy and UTC epoch start to replay the same report on an existing Recorder export. Result comparisons cover every measured run. The JSON includes SQL, dataset hashes, startup and tail timings, and each query’s observed routing.

[Benchmark harness](https://github.com/shaginhekvs/kairnsdb/blob/main/bench/bench_downstream_workloads.py) · [Raw results and provenance](https://github.com/shaginhekvs/kairnsdb/blob/main/bench/downstream_workload_results.json) · [Historical preloaded Arrow microbenchmark](https://github.com/shaginhekvs/kairnsdb/blob/main/bench/nsys_trace_results.json)
