# KairnsDB Documentation

Welcome to the **KairnsDB** documentation. KairnsDB makes SQLite great again for hybrid transactional and analytical workloads (HTAP) by decoupling columnar storage and vectorized execution behind SQLite's standard C-API—without changing your SQL dialect, schema, or single-file durability.

## Documentation Index

- **[Python Quickstart & Existing SQLite (`python_existing_sqlite.md`)](python_existing_sqlite.md)** — Start here: connect Python directly to any existing `.db` file with zero migration (`python/kairnsdb.py`).
- **[C++20 Getting Started (`getting_started.md`)](getting_started.md)** — Build the native C++20 shim, drop-in `LtapConnection`, and choose an execution tier.
- **[Practical Guides (`guides.md`)](guides.md)** — Step-by-step recipes for swapping backends, accelerating `nsys` GPU traces, Raspberry Pi deployment, CH-benCHmark HTAP, and writing custom CPU/GPU/NPU plugins.
- **[Downstream Python Benchmarks](downstream_benchmarks.md)** covers Nsight Systems, Datasette, Dogsheep, and Home Assistant Recorder, with setup costs, query routing, and parity.
- **[Architecture (`architecture.md`)](architecture.md)** — Strict Two-Plane Separation, Plane 1 post-WAL CDC & Two-Tier BumpArena/EBR storage, Plane 2 `OlapEngineVTable` C-ABI, and 3-Tier Dynamic Typing soundness.
- **[GPU, SIMD & Accelerator Execution (`gpu_execution.md`)](gpu_execution.md)** — Portable CPU SIMD (AVX2/AVX-512/NEON), optional Apple Metal UMA persistent `MTLBuffer` pinning (106.6 GB/s), exact `INT64` decimal & radix `GROUP BY` shaders, roofline model, and extensibility to CUDA/Vulkan/NPU.
- **[Embedded & Edge Deployment (`embedded_edge.md`)](embedded_edge.md)** — Three-axis Pareto frontier (Binary Size × Peak RSS × Speedup) for Raspberry Pi and edge devices (`KairnsDB-Micro` 87 KB, `DataFusion-Lite` 13.5 MB, `KairnsDB-Hybrid`).
- **[Development & Contributing (`DEVELOPMENT.md`)](DEVELOPMENT.md)** — Building, running tests, grammar fuzzing, TLA+ model checking, and adding a new CPU, GPU, or NPU plugin.
- **[Glossary (`glossary.md`)](glossary.md)** — Plain-language definitions of SQLite internals (`xBestIndex`, WAL read-marks, `sqlite3_preupdate_hook`, `sqlite3_wal_hook`), Substrait, Arrow C Data Interface, EBR, and UMA.

## Key Enhancements at a Glance

| Enhancement | Actual Runtime (Baseline → KairnsDB) | Speedup / Impact |
| :--- | :--- | :--- |
| **Zero-ETL Substrait Offload** | TPC-H SF=0.25: `146.7 ms → 7.80 ms`; SF=1 (6M rows): `841.5 ms → 22.4 ms` | **24.8×–43.6×** geomean (**34/34** Substrait) |
| **WAL Read-Mark Decoupling** | CH-benCHmark 8 streams: `219.2 → 3,298.3 TPS`; WAL `135.4 MB → 482.8 KB` | **15.0×** OLTP TPS, **280×–2,054×** smaller WAL |
| **Downstream GPU Trace (`nsys`)** | Real 234K-event summary through the Python API: `240.8 ms → 16.9 ms` | **14.2×** warm with DuckDB (5.77 s to open and mirror) |
| **DuckDB Zero-Copy Arrow Scan** | 500K rows: `65.30 ms → 0.26 ms` (`COUNT(*)`), `62.11 ms → 1.78 ms` (`SUM`) | **26.08×** geomean (max **249.33×**) |
| **Persistent Metal UMA Pinning** | 32M rows: FP32 `7.94 ms → 3.60 ms`; `INT64` `35.86 ms → 7.74 ms`; Radix `20.25 ms → 12.44 ms` | **2.20×**, **4.63×**, **1.63×** (up to **106.6 GB/s**) |
| **Embedded `KairnsDB-Micro`** | 200-query oracle avg: `9.63 ms → 1.46 ms` (0.44 ms cold-start, 44.2 MB RSS) | **6.10×** geomean in **87 KB** stripped |
| **Correctness & Verification** | 6,000 fuzzed SQLite queries + 195,874 TLA+ TLC states | **100%** analytical SQL, **0** silent divergences |
