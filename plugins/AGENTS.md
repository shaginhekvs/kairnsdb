# plugins/ — Swappable Plane 2 Execution Backends

Every subdirectory implements an independent shared library exporting `sqlite_ltap_plugin_init` conforming to `include/sqlite_olap_plugin.h`. Plugins are interchangeable via `dlopen` with zero changes to `src/`.

## Available Backends
- `plugins/micro_simd/` (`libkairn_micro.dylib`, **87 KB stripped**, Tier 1): Pure C++20 NEON/SIMD SPJGA engine with zero external dependencies, `BumpArena` selection vectors, and zero-alloc `string_view` flat hash aggregation. Compiled with `-Os -fvisibility=hidden` (export `sqlite_ltap_plugin_init` with `__attribute__((visibility("default")))`). Target ≥90% `llvm-cov` line coverage.
- `plugins/datafusion/` (`libltap_datafusion.dylib`, **13.5 MB `release-lite`**, Tier 2 Primary): Rust `cdylib` implementing native Substrait roundtrip (`to_substrait_plan` → `from_substrait_plan`) and Arrow C Data Interface (`FFI_ArrowArrayStream`). Always optimize logical plans via `ctx.state().optimize(...)` before `to_substrait_plan` so `COUNT(*)` wildcards are rewritten. Build with `make datafusion-lite`.
- `plugins/duckdb/` (`libltap_duckdb.dylib`, Tier 3 Secondary): C++ DuckDB 2.0 plugin proving cross-language ABI modularity. Uses `<duckdb.h>` C API; supports cooperative `duckdb_interrupt`.
- `plugins/metal_simd/` (`libltap_metal_simd.dylib`, Hardware Showcase): Objective-C++20 Apple Metal UMA (`float4` coalesced compute shaders, 16 KB zero-copy `newBufferWithBytesNoCopy`) + ARM NEON FP32 SIMD with roofline-gated dispatch. Note: Apple GPUs have no native FP64 in MSL; use FP32 or fixed-point `int64_t`.

## Adding a Plugin
Never add engine-specific `#ifdef` branches inside `src/`. Negotiate capabilities strictly via `OlapCapabilities` and fail closed from `compile_*` for unsupported SQL/Substrait ops.
