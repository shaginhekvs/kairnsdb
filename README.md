<p align="center">
  <img src="docs/assets/kairnsdb-logo.jpg" alt="KairnsDB Logo" width="120" style="border-radius: 18px;" />
</p>

<h1 align="center">KairnsDB</h1>

<p align="center">
  <strong>Making SQLite Great Again with Decoupled Columnar Analytics and Modular Substrait Execution</strong><br/>
  <a href="https://shaginhekvs.github.io/kairnsdb/">Website &amp; Docs</a> &middot;
  <a href="docs/python_existing_sqlite.md">Python &amp; Existing SQLite</a> &middot;
  <a href="docs/getting_started.md">C++ Getting Started</a> &middot;
  <a href="docs/guides.md">Guides</a> &middot;
  <a href="paper/kairnsdb_paper.pdf">Research Paper (PDF)</a>
</p>

KairnsDB accelerates analytical queries (OLAP) directly behind SQLite's standard SQL C-API while keeping SQLite's B-tree/WAL transactional engine (OLTP) untouched. By decoupling analytical reads from SQLite WAL read-marks across a strict two-plane architecture, KairnsDB connects SQLite to any compatible CPU, GPU, or NPU backend, delivering **24.8×–47.0× geometric-mean OLAP speedup** across TPC-H (SF=0.25 & SF=1) and CH-benCHmark, **15.0× higher TPC-C OLTP throughput** under 8-stream CH-benCHmark HTAP, and an **87 KB stripped** Raspberry Pi-friendly micro-engine (**KairnsDB-Micro** / **KairnsDB-Hybrid**).

Through the public Python API, KairnsDB with DuckDB ran a kernel summary on a real Nsight Systems SQLite export in **16.9 ms versus 240.8 ms** for stock SQLite. All 112 result rows matched. Opening the export and building the columnar snapshot took **5.77 s**. [Downstream benchmarks, including Datasette, Dogsheep, and Recorder](docs/downstream_benchmarks.md)

> **Why "KairnsDB"?** A *cairn* is a stacked stone trail marker built rock-by-rock—evoking both KairnsDB's layered, immutable columnar segments (L0 Arrow deltas compacted into BitPacked L1 segments) and its role as a lightweight, durable wayfinder routing SQL queries cleanly between SQLite's OLTP engine and swappable analytical or accelerator backends.

## Swap In in 1 Line (Swap Out in 1 Line)

Install from PyPI (`pip install kairnsdb`) and keep your existing `.db` file, schema, and SQL queries untouched:

```diff
- import sqlite3
+ import kairnsdb as sqlite3   # 1-line swap-in — revert anytime, zero lock-in!

  conn = sqlite3.connect("my_existing_app.db")
  rows = conn.execute("SELECT category, COUNT(*), SUM(amount) FROM orders GROUP BY category").fetchall()
```

### Prebuilt Binary (Apple Silicon `macOS arm64`)

Download the ready-to-use **6.4 MB** prebuilt bundle (`libsqlite_ltap.a`, 87 KB `libkairn_micro.dylib`, 13.5 MB `libltap_datafusion.dylib`, `libltap_duckdb.dylib`, `libltap_metal_simd.dylib`, headers, and `python/kairnsdb.py`):

```bash
curl -LO https://github.com/shaginhekvs/kairnsdb/releases/download/v0.1.0/kairnsdb-v0.1.0-macos-arm64.tar.gz
tar -xzf kairnsdb-v0.1.0-macos-arm64.tar.gz
```
*(Linux/Windows builds coming soon—or build from source via `make build`.)*

![KairnsDB Two-Plane Architecture](paper/figures/fig_architecture.png)

## Key Highlights (Apple M1 Pro, 16 GB UMA)

| Architectural Tier | Stripped Binary | Cold `dlopen` | Peak RSS | SQL Coverage | Geomean Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: KairnsDB-Micro** (C++20 NEON) | **0.085 MB (87 KB)** | **0.44 ms** | **44.2 MB** | 100% SPJGA (200/200) | 6.10× (max 39.4×) |
| **Tier 2: DataFusion-Lite** (Rust C-ABI) | **13.48 MB** *(−81.9%)* | 1.90 ms | 434.1 MB | **34/34 (100%)** | **24.76×** (max 710.1×) |
| **Tier 3: DuckDB 2.0** (C++ C-ABI) | 55.73 MB | 7.84 ms | 437.8 MB | **34/34 (100%)** | 22.72× (max 672.5×) |
| **Tier 4: KairnsDB-Hybrid** *(Recommended)* | **0.085 MB** *(+lazy 13.5 MB)* | **0.44 ms** | **44.2 MB** *(SPJGA)* | **34/34 (100%)** | **24.76×** (max 710.1×) |

- **Formal Verification**: TLA+ TLC exhaustively verified **195,874 states** (31,426 distinct, depth 20) with **0 errors** across 5 safety invariants (`tla/SqliteLtapSI.tla`).
- **Differential Correctness & Fuzzing**: **6,000-query** SQLite SQL fuzzer + SQLancer TLP/NoREC oracles achieved **100% analytical SQL coverage** with **0 silent divergences** (`tests/fuzz/sqlite_fuzzer.py`), plus **22/22** exact parity at TPC-H SF=1 (`tests/test_tpch_sf1.py`) and **10/10** on CH-benCHmark (`bench/bench_ch_benchmark.py`).
- **Code Coverage**: **92.66%** line coverage on `kairn_micro_plugin.cpp` and **90.03%** across core C++20 modules (94.66% storage, 94.23% router, 91.30% storage headers, 90.62% allocator).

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
- `paper/` — Research manuscript ([kairnsdb_paper.pdf](paper/kairnsdb_paper.pdf), [index.html](paper/index.html), LaTeX source, figures, and `claims.json` provenance).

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

---

## AI & Agentic Engineering Disclosure

KairnsDB was designed by **Keshav Singh** as system architect and implemented collaboratively with **Google Antigravity (Gemini)** using a structured, verification-first multi-agent workflow:

- **Adversarial Architecture Arena**: Three independent specialist subagents (LTAP Storage, Substrait Query Engine, and Hardware/Allocator) proposed competing designs that were stress-tested by two adversarial critics (Correctness Saboteur and Systems Rigor Auditor) to surface SQLite edge cases (savepoint rollback semantics, post-WAL commit publication, dynamic-typing hazards, and WAL read-mark starvation) prior to implementation.
- **Bounded Empirical Hill-Climbing**: Engine selection, persistent Apple Metal UMA buffer pinning, DuckDB zero-copy Arrow replacement scans, and the 4-tier Raspberry Pi Pareto frontier (`KairnsDB-Micro` / `DataFusion-Lite` / `KairnsDB-Hybrid`) were driven by iterative, benchmark-gated hill-climbing rather than speculative design.
- **Automated Verification Loop**: Every core invariant and performance claim was validated mechanically via a 6,000-query SQLite grammar fuzzer + SQLancer TLP/NoREC differential oracles (0 silent divergences), formal TLA+ TLC model checking (195,874 states, 0 errors), live `dlopen` dual-plugin C++20 tests, and ≥90% `llvm-cov` source coverage, with all paper metrics traced directly to raw logs in `bench/` and `paper/claims.json`.
- **Modular Agent Context**: Every subsystem directory ships a local `AGENTS.md` (indexed by root [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md)) so both human contributors and coding agents can safely extend KairnsDB while preserving its safety invariants.
