# plugins/ — Swappable Plane 2 Execution Backends

Every subdirectory builds an independent shared library exporting a single C symbol (`sqlite_ltap_plugin_init`) conforming to `include/sqlite_olap_plugin.h`. Backends load dynamically via `dlopen` with zero changes to `src/`.

## Existing Backends
- `plugins/micro_simd/` (`libkairn_micro`): Dependency-free C++20 portable SIMD SPJGA micro-engine for embedded/edge targets (e.g., Raspberry Pi). Built with `-Os -fvisibility=hidden`; export `sqlite_ltap_plugin_init` with `__attribute__((visibility("default")))`.
- `plugins/datafusion/` (`libltap_datafusion`): Rust `cdylib` implementing native Substrait roundtrip (`to_substrait_plan` → `from_substrait_plan`) and Arrow C Data Interface (`FFI_ArrowArrayStream`). Always optimize plans via `ctx.state().optimize(...)` before `to_substrait_plan` so `COUNT(*)` wildcards rewrite cleanly. Build with `make datafusion-lite`.
- `plugins/duckdb/` (`libltap_duckdb`): C++ DuckDB 2.0 plugin using a zero-copy Arrow replacement scan (`kairn_arrow_scan` + `projection_pushdown` + `duckdb_data_chunk_from_arrow`) and cooperative `duckdb_interrupt`.
- `plugins/metal_simd/` (`libltap_metal_simd`): Optional Apple Silicon hardware backend with persistent L1 `MTLBuffer` caching, FP32/INT64 decimal filter-agg and radix `GROUP BY` Metal shaders, and ARM NEON fallback. (Note: Metal Shading Language lacks native FP64; use FP32 or exact fixed-point `int64_t`.)

## Recipe: Adding a New CPU, GPU, or NPU Backend
1. Create `plugins/<your_backend>/` and add a shared library target in `CMakeLists.txt` (or Cargo/Meson build hook in `Makefile`).
2. Implement `sqlite_ltap_plugin_init` populating `OlapEngineVTable` (`get_capabilities`, `compile_substrait` and/or `compile_sql`, `execute`, `cancel`, `destroy_*`).
3. Consume input tables zero-copy via `SnapshotToken::open_table_stream` (`ArrowArrayStream`) and return results as an `ArrowArrayStream`.
4. **Fail closed**: Return non-zero from `compile_*` for any unsupported SQL/Substrait operator so `LtapStmt` falls back cleanly to stock SQLite.
5. **Zero core coupling**: Never add backend-specific `#ifdef`s in `src/`. Advertise features strictly via `OlapCapabilities`.
6. Add a live `dlopen` + differential parity test in `tests/test_sqlite_ltap.cpp` verifying exact value and storage-class parity against Stock SQLite.
