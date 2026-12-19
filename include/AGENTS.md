# include/ — Public C-ABI & Core Headers

## Scope
Defines the binary-stable C-ABI boundary between Plane 1 (Storage/Shim) and Plane 2 (Pluggable Execution Engines), plus core C++20 header-only memory primitives.

## Files & Invariants
- `arrow_c_data.h`: Standard Apache Arrow C Data & Stream Interface (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`). **Never modify struct field order or types**—Rust (`arrow::ffi_stream`) and C++ plugins rely on exact binary compatibility.
- `sqlite_olap_plugin.h`: Pure C-ABI (`SQLITE_LTAP_PLUGIN_ABI_VERSION`, `OlapCapabilities`, `SnapshotToken`, `OlapEngineVTable`, `sqlite_ltap_plugin_init_fn`). Any breaking change requires bumping `SQLITE_LTAP_PLUGIN_ABI_VERSION` and updating every plugin under `plugins/`.
- `ltap_allocator.hpp`:
  - `kPageAlign = 16384` (16 KB) is **mandatory** for Apple Silicon zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy`) and also satisfies x86 4 KB pages and AVX-512 alignment.
  - `MemoryPool` enforces a hard byte cap and 85% spill threshold; never couple this pool to SQLite's heap.
  - `BumpArena` guarantees $O(1)$ bulk `reset()` with zero per-object `free()`.
  - `EpochManager` (EBR) guarantees no retired object is freed while any active `ReadGuard` holds an older or equal epoch.
- `ltap_storage.hpp`, `ltap_router.hpp`, `ltap_shim.hpp`: Core Plane 1 and frontend C++20 interfaces.
