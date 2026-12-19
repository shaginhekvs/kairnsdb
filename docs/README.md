# KairnDB Documentation

Welcome to the **KairnDB** documentation. KairnDB makes SQLite great again for hybrid transactional and analytical workloads (HTAP) by decoupling columnar storage and vectorized execution behind SQLite's standard C-API—without changing your SQL dialect, schema, or single-file durability.

## Documentation Index

- **[Python Quickstart & Existing SQLite (`python_existing_sqlite.md`)](python_existing_sqlite.md)** — Start here: connect Python directly to any existing `.db` file with zero migration (`python/kairndb.py`).
- **[C++20 Getting Started (`getting_started.md`)](getting_started.md)** — Build the native C++20 shim, drop-in `LtapConnection`, and choose an execution tier.
- **[Practical Guides (`guides.md`)](guides.md)** — Step-by-step recipes for swapping backends, accelerating `nsys` GPU traces, Raspberry Pi deployment, CH-benCHmark HTAP, and writing custom CPU/GPU/NPU plugins.
- **[Architecture (`architecture.md`)](architecture.md)** — Strict Two-Plane Separation, Plane 1 post-WAL CDC & Two-Tier BumpArena/EBR storage, Plane 2 `OlapEngineVTable` C-ABI, and 3-Tier Dynamic Typing soundness.
- **[GPU, SIMD & Accelerator Execution (`gpu_execution.md`)](gpu_execution.md)** — Portable CPU SIMD (AVX2/AVX-512/NEON), optional Apple Metal UMA persistent `MTLBuffer` pinning (106.6 GB/s), exact `INT64` decimal & radix `GROUP BY` shaders, roofline model, and extensibility to CUDA/Vulkan/NPU.
- **[Embedded & Edge Deployment (`embedded_edge.md`)](embedded_edge.md)** — Three-axis Pareto frontier (Binary Size × Peak RSS × Speedup) for Raspberry Pi and edge devices (`KairnDB-Micro` 87 KB, `DataFusion-Lite` 13.5 MB, `KairnDB-Hybrid`).
- **[Development & Contributing (`DEVELOPMENT.md`)](DEVELOPMENT.md)** — Building, running tests, grammar fuzzing, TLA+ model checking, and adding a new CPU, GPU, or NPU plugin.
- **[Glossary (`glossary.md`)](glossary.md)** — Plain-language definitions of SQLite internals (`xBestIndex`, WAL read-marks, `sqlite3_preupdate_hook`, `sqlite3_wal_hook`), Substrait, Arrow C Data Interface, EBR, and UMA.

## Key Enhancements at a Glance

| Enhancement | Verified Impact (Apple M1 Pro) |
| :--- | :--- |
| **Zero-ETL Substrait Offload** | **24.8×** (TPC-H SF=0.25) to **34.3×–43.6×** (TPC-H SF=1, 6M rows) geomean OLAP speedup; **34/34** Substrait coverage |
| **WAL Read-Mark Decoupling** | **15.0×** higher TPC-C OLTP throughput & **280×–2,054×** smaller WAL under CH-benCHmark concurrent HTAP |
| **Downstream GPU Trace (`nsys`)** | **83.1×–108.6×** geomean speedup (up to **301.7×** over indexed SQLite) on 5M-kernel traces |
| **DuckDB Zero-Copy Arrow Scan** | **26.08×** geomean speedup (up to **249.33×** on `COUNT(*)`) over row-by-row appender copy |
| **Persistent Metal UMA Pinning** | **106.6 GB/s** FP32 (**2.30×** over NEON), **99.2 GB/s** exact `INT64` decimal (**4.63×**), **30.9 GB/s** radix `GROUP BY` (**1.63×**) |
| **Embedded `KairnDB-Micro`** | **87 KB** stripped binary, **0.44 ms** cold-start, **44.2 MB** peak RSS, **6.10×** geomean speedup |
| **Correctness & Verification** | **6,000-query** SQLite fuzzer (**100%** analytical SQL, **0** divergences) + **195,874** TLA+ states verified (**0** errors) |
