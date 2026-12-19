# Development & Contributing Guide

KairnsDB is designed for modular, low-friction contributions from both human engineers and coding agents. Every subsystem directory contains a local `AGENTS.md` documenting local invariants and verification commands.

## Prerequisites

- **C++20 compiler** (AppleClang 17+ / Clang 17+ / GCC 12+), **CMake ≥ 3.22**, **Ninja**
- **SQLite 3** (development headers & library)
- **Optional**: **Rust / Cargo** + `protoc` (for `plugins/datafusion/`), **DuckDB C library** (`libduckdb`, for `plugins/duckdb/`), **Python 3.12** (for fuzzer & benchmarks), **Tectonic** (for paper PDF)

## Build & Test Commands

```bash
make build           # Build C++20 core + DuckDB + Metal/SIMD + KairnsDB-Micro
make test            # Run C++ unit/dual-plugin suite + 200-query KairnsDB-Micro oracle
make datafusion-lite # Build size-optimized 13.5 MB Rust DataFusion C-ABI plugin
make fuzz            # Run 6,000-query SQLite grammar fuzzer + SQLancer TLP/NoREC
make test-sf1        # Run full 22-query TPC-H SF=1 (6.0M rows) parity check
make coverage        # Generate llvm-cov line/function coverage reports (>=90% target)
make paper           # Recompile paper/main.pdf and paper/kairnsdb_paper.pdf
```

## Adding a New Plane 2 Plugin (CPU, GPU, or NPU)

1. Create `plugins/<your_backend>/` and register a shared-library target in `CMakeLists.txt`.
2. Export `sqlite_ltap_plugin_init` filling `OlapEngineVTable` (`include/sqlite_olap_plugin.h`).
3. Consume Plane 1 tables via `SnapshotToken::open_table_stream` (`ArrowArrayStream`) and return results as an `ArrowArrayStream`.
4. Return non-zero from `compile_*` for unsupported SQL/Substrait constructs so `LtapStmt` fails closed to Stock SQLite.
5. Add a live `dlopen` differential parity test in `tests/test_sqlite_ltap.cpp` verifying exact value and SQLite storage-class parity.

## Formal TLA+ Model Checking

If your change affects WAL commit publication, checkpoint bounds, EBR epochs, or crash recovery, update `tla/SqliteLtapSI.tla` and verify with TLC:

```bash
java -XX:+UseParallelGC -cp tla/tla2tools.jar tlc2.TLC \
  -workers auto -config tla/SqliteLtapSI.cfg tla/SqliteLtapSI.tla
```
