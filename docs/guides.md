# Practical Guides

Step-by-step recipes for deploying KairnsDB across desktop, data-engineering, GPU-profiling, and edge/embedded workloads.

---

## Guide 1: Swapping Analytical Backends at Runtime

KairnsDB's `OlapEngineVTable` C-ABI decouples your application from any single query engine. Swap between Rust DataFusion, C++ DuckDB, `KairnsDB-Micro`, or a custom GPU/NPU plugin with a single `load_plugin()` call—zero recompilation and zero SQL changes:

```cpp
// Use Rust DataFusion (100% native Substrait coverage, 13.5 MB stripped)
conn.load_plugin("plugins/datafusion/target/release-lite/libltap_datafusion.dylib", "{}", err);

// Or swap to DuckDB 2.0 Zero-Copy Arrow Replacement Scan (kairn_arrow_scan)
conn.load_plugin("build/libltap_duckdb.dylib", "{}", err);

// Or swap to KairnsDB-Micro (87 KB, 0.44 ms cold-start, zero external deps)
conn.load_plugin("build/libkairn_micro.dylib", "{}", err);
```

Any query using an unsupported construct automatically **fails closed** to Stock SQLite WAL with zero silent divergences.

---

## Guide 2: Accelerating NVIDIA Nsight Systems (`nsys`) GPU Traces

`nsys export --type=sqlite profile.nsys-rep` creates a SQLite file that you can query from Python. On a public H100 export with 234,238 kernel events, the six-column kernel summary took **240.8 ms** with stock SQLite and **16.9 ms** with KairnsDB and DuckDB after opening the database. Both returned the same 112 rows. Opening and mirroring the export took **5.77 s** with DuckDB.

The [Python quickstart](python_existing_sqlite.md#5-summarizing-an-nvidia-nsight-systems-export) shows the query. The [downstream benchmarks](downstream_benchmarks.md) include a reproduction command, the DataFusion identifier fix for this query, and the separate five-million-event synthetic replay.

---

## Guide 3: Deploying `KairnsDB-Micro` on Raspberry Pi (64-Bit ARMv8)

On edge Linux devices with tight RAM and flash budgets (≤512 MB RAM), cross-compile the core library and the **87 KB** `KairnsDB-Micro` SIMD plugin using our included toolchain:

```bash
cmake -B build-rpi -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-rpi-aarch64.cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-rpi --target sqlite_ltap kairn_micro
```

For `KairnsDB-Hybrid` mode, ship `libkairn_micro.so` compiled-in (44.2 MB peak RSS, 0.44 ms init) and place `libltap_datafusion.so` (13.5 MB) alongside it for lazy `dlopen` only on complex multi-way joins or window queries.

---

## Guide 4: Running the CH-benCHmark HTAP Concurrency Suite

Measure mixed TPC-C OLTP (`New-Order`, `Payment`, `Order-Status`) running concurrently with 0–8 streams of 10 CH-benCHmark analytical queries:

```bash
bench/engine-bakeoff/.venv/bin/python bench/bench_ch_benchmark.py
```

Watch Stock SQLite WAL bloat to >1 GB at 2 streams while KairnsDB holds the WAL flat at ~480 KB and sustains **15.0×** higher OLTP throughput at 8 streams.

---

## Guide 5: Writing a Custom CPU, GPU, or NPU Plugin

1. Include `include/sqlite_olap_plugin.h` and `include/arrow_c_data.h`.
2. Export `extern "C" int sqlite_ltap_plugin_init(const char* config_json, void** out_engine, OlapEngineVTable* out_vtable)`.
3. Implement `get_capabilities`, `compile_substrait` (and/or `compile_sql`), `execute` (reading `SnapshotToken::open_table_stream` as `ArrowArrayStream`), `cancel`, and `destroy_*`.
4. Return non-zero from `compile_*` for unsupported operators to trigger fail-closed SQLite fallback.
5. Verify with `make test` and `make fuzz` (0 silent divergences).
