# include/ — Public C-ABI & Core Headers

## Purpose
Defines the binary-stable C-ABI boundary between Plane 1 (Storage/Shim) and Plane 2 (Pluggable Execution Engines), plus header-only memory management primitives.

## Files & Contribution Rules
- `arrow_c_data.h`: Standard Apache Arrow C Data & Stream Interface (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`). **Never reorder or alter struct fields** — Rust (`arrow::ffi_stream`), C++, and external plugins rely on exact ABI layout.
- `sqlite_olap_plugin.h`: Pure C-ABI (`SQLITE_LTAP_PLUGIN_ABI_VERSION`, `OlapCapabilities`, `SnapshotToken`, `OlapEngineVTable`, `sqlite_ltap_plugin_init_fn`).
  - Prefer adding new optional capability flags (`LTAP_CAP_*`) or trailing nullable function pointers rather than breaking existing fields.
  - Any breaking ABI change must bump `SQLITE_LTAP_PLUGIN_ABI_VERSION` and update every plugin under `plugins/`.
- `ltap_allocator.hpp`:
  - `MemoryPool` enforces a hard byte cap and 85% spill threshold; never couple it to SQLite's internal heap.
  - Buffers align to `kPageAlign` (16 KB covers macOS/Apple Silicon Metal UMA pages as well as 4 KB Linux/Windows pages and 64-byte AVX-512/NEON cache lines).
  - `BumpArena` must preserve $O(1)$ bulk `reset()` with zero per-object `free()`.
  - `EpochManager` (EBR) must never reclaim a retired object while any active `ReadGuard` holds an epoch $\le$ the retirement epoch.
- `ltap_storage.hpp`, `ltap_router.hpp`, `ltap_shim.hpp`: Core Plane 1 and C-API shim interfaces.

## Verification
After any header edit, run `make build && make test && make coverage` and rebuild any affected plugins (e.g., `make datafusion-lite` if `sqlite_olap_plugin.h` changed).
