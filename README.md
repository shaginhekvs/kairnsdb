# KairnDB

**Decoupled Zero-ETL Columnar Analytics and Modular Substrait Execution for Embedded SQLite HTAP**

KairnDB accelerates analytical queries (OLAP) directly behind SQLite's standard SQL C-API while keeping SQLite's B-tree/WAL transactional engine (OLTP) untouched. By decoupling analytical reads from SQLite WAL read-marks across a strict two-plane architecture, KairnDB delivers **24.8× geometric-mean OLAP speedup** (up to **710×** on TPC-H Q05) and **5.31× higher OLTP throughput** (33.1× smaller peak WAL) under heavy 8-stream HTAP concurrency, while scaling down to an **87 KB stripped** Raspberry Pi-friendly micro-engine (**KairnDB-Micro** / **KairnDB-Hybrid**).

![KairnDB Two-Plane Architecture](paper/figures/fig_architecture.png)

## Key Highlights (Apple M1 Pro, 16 GB UMA)

| Architectural Tier | Stripped Binary | Cold `dlopen` | Peak RSS | SQL Coverage | Geomean Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: KairnDB-Micro** (C++20 NEON) | **0.085 MB (87 KB)** | **0.44 ms** | **44.2 MB** | 100% SPJGA (200/200) | 6.10× (max 39.4×) |
| **Tier 2: DataFusion-Lite** (Rust C-ABI) | **13.48 MB** *(−81.9%)* | 1.90 ms | 434.1 MB | **34/34 (100%)** | **24.76×** (max 710.1×) |
| **Tier 3: DuckDB 2.0** (C++ C-ABI) | 55.73 MB | 7.84 ms | 437.8 MB | **34/34 (100%)** | 22.72× (max 672.5×) |
| **Tier 4: KairnDB-Hybrid** *(Recommended)* | **0.085 MB** *(+lazy 13.5 MB)* | **0.44 ms** | **44.2 MB** *(SPJGA)* | **34/34 (100%)** | **24.76×** (max 710.1×) |

- **Formal Verification**: TLA+ TLC exhaustively verified **195,874 states** (31,426 distinct, depth 20) with **0 errors** across 5 safety invariants (`tla/SqliteLtapSI.tla`).
- **Differential Correctness**: **200/200** randomized SPJGA queries matched Stock SQLite with **0 silent divergences** across KairnDB-Micro, DataFusion Substrait, and DuckDB.
- **Code Coverage**: **92.66%** line coverage on `kairn_micro_plugin.cpp` and **87.23%** across core C++20 modules (94.66% storage, 93.48% router, 90.62% allocator).

## Repository Layout

Each subsystem directory contains its own `AGENTS.md` documenting local invariants, build targets, and verification checks:

- `include/` — Public C-ABI (`sqlite_olap_plugin.h`, `arrow_c_data.h`), Two-Tier Allocator (`ltap_allocator.hpp`), Plane 1 & Shim headers.
- `src/` — Core C++20 implementation (`storage/`, `compiler/`, `shim/`).
- `plugins/` — Swappable Plane 2 execution engines behind `OlapEngineVTable`:
  - `plugins/micro_simd/` — Ultra-tiny pure C++20 NEON/SIMD SPJGA engine (87 KB stripped).
  - `plugins/datafusion/` — Rust DataFusion + Substrait C-ABI plugin (13.5 MB `release-lite`).
  - `plugins/duckdb/` — C++ DuckDB 2.0 C-ABI plugin.
  - `plugins/metal_simd/` — Apple Metal UMA zero-copy + ARM NEON peer backend.
- `tests/` — Dual-plugin C++20 test suite (10,325 assertions).
- `tla/` — Formal TLA+ specification (`SqliteLtapSI.tla` / `.cfg`).
- `bench/` — Reproducible TPC-H, HTAP concurrency, hardware roofline, and 4-tier Pareto benchmarks.
- `cmake/` — Raspberry Pi OS 64-bit (`aarch64-linux-gnu`) cross-compilation toolchain.
- `paper/` — Research manuscript ([kairn_paper.pdf](paper/kairn_paper.pdf), [index.html](paper/index.html), LaTeX source, figures, and `claims.json` provenance).

## Quickstart

```bash
# Build core C++20 library, plugins, and tests
make build

# Run C++ unit, adversarial, and dual-plugin tests
make test

# Build stripped Rust DataFusion-Lite plugin (13.5 MB)
make datafusion-lite

# Generate LLVM source-based code coverage report
make coverage

# Build paper PDF (requires tectonic)
make paper
```

### Raspberry Pi OS (64-bit ARMv8-A) Cross-Compile
```bash
cmake -B build-rpi -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-rpi-aarch64.cmake
cmake --build build-rpi --target sqlite_ltap kairn_micro
```

## License
MIT License — Copyright (c) 2026 Keshav Singh. See [LICENSE](LICENSE).
