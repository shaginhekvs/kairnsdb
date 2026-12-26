cmake_minimum_required(VERSION 3.22)
project(sqlite_ltap LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

option(LTAP_COVERAGE "Enable LLVM source-based code coverage" OFF)
option(LTAP_SANITIZE "Enable AddressSanitizer + UBSan" OFF)

if(LTAP_COVERAGE)
  add_compile_options(-fprofile-instr-generate -fcoverage-mapping -O0 -g)
  add_link_options(-fprofile-instr-generate -fcoverage-mapping)
elseif(LTAP_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
  add_link_options(-fsanitize=address,undefined)
else()
  add_compile_options(-O3 -DNDEBUG)
endif()

# Homebrew paths on Apple Silicon
set(HOMEBREW_PREFIX "/opt/homebrew")
include_directories(
  ${CMAKE_SOURCE_DIR}/include
  ${HOMEBREW_PREFIX}/opt/sqlite/include
  ${HOMEBREW_PREFIX}/include
)
link_directories(
  ${HOMEBREW_PREFIX}/opt/sqlite/lib
  ${HOMEBREW_PREFIX}/lib
)

# Core Plane 1 + C-API Shim library
add_library(sqlite_ltap STATIC
  src/storage/ltap_storage.cpp
  src/compiler/ltap_router.cpp
  src/shim/ltap_shim.cpp
)
target_link_libraries(sqlite_ltap PUBLIC sqlite3 dl pthread)

# Plugin B: DuckDB C++ C-ABI plugin (Secondary Modularity Backend)
add_library(ltap_duckdb SHARED
  plugins/duckdb/duckdb_plugin.cpp
)
target_link_libraries(ltap_duckdb PRIVATE duckdb)
set_target_properties(ltap_duckdb PROPERTIES OUTPUT_NAME "ltap_duckdb")

# Plugin C: Apple Metal UMA + ARM NEON/AVX2 SIMD Peer Backend
add_library(ltap_metal_simd SHARED
  plugins/metal_simd/metal_simd_plugin.mm
)
target_link_libraries(ltap_metal_simd PRIVATE
  "-framework Metal"
  "-framework Foundation"
)
set_target_properties(ltap_metal_simd PROPERTIES OUTPUT_NAME "ltap_metal_simd")

# Plugin D (Tier 1 Embedded / Raspberry Pi): Ultra-Tiny Pure C++20 NEON/SIMD SPJGA Micro-Engine
# Zero external runtime dependencies (no Arrow, no DuckDB, no DataFusion, no Protobuf).
add_library(kairn_micro SHARED
  plugins/micro_simd/kairn_micro_plugin.cpp
)
target_compile_options(kairn_micro PRIVATE -Os -fvisibility=hidden)
set_target_properties(kairn_micro PROPERTIES OUTPUT_NAME "kairn_micro")

# Comprehensive C++ test suite (allocator, EBR, bitpacking, router, savepoints, DuckDB plugin, Metal/SIMD)
add_executable(test_sqlite_ltap
  tests/test_sqlite_ltap.cpp
)
target_link_libraries(test_sqlite_ltap PRIVATE sqlite_ltap ltap_metal_simd)

# Embedded Pareto & 200-Query Differential Oracle C++ Benchmark (Kairn-Micro vs DuckDB vs DataFusion vs Hybrid)
add_executable(bench_kairn_pareto
  bench/bench_kairn_pareto.cpp
)
target_link_libraries(bench_kairn_pareto PRIVATE sqlite_ltap)

# Native C++ Roofline & Allocator Benchmark executable
add_executable(bench_native_hardware
  bench/bench_native_hardware.cpp
)
target_link_libraries(bench_native_hardware PRIVATE sqlite_ltap ltap_metal_simd)

# DuckDB Appender vs Zero-Copy Arrow Replacement Scan A/B Benchmark
add_executable(bench_duckdb_zerocopy
  bench/bench_duckdb_zerocopy.cpp
)
target_link_libraries(bench_duckdb_zerocopy PRIVATE sqlite_ltap)

# Native C++20/Rust nycflights13 route report benchmark
add_executable(bench_nycflights13_native
  bench/bench_nycflights13_native.cpp
)
target_link_libraries(bench_nycflights13_native PRIVATE sqlite_ltap)
