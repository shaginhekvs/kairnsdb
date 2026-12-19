# Embedded & Edge Deployment (Raspberry Pi Pareto Frontier)

Edge and embedded targets—such as 64-bit ARMv8 Raspberry Pi boards with ≤512 MB RAM budgets—cannot afford 55–75 MB analytical binaries or 450 MB resident memory footprints. KairnSDB maps the three-axis Pareto frontier (**Stripped Binary Size × Peak RSS × OLAP Speedup / SQL Coverage**) across four swappable tiers behind the identical `OlapEngineVTable` C-ABI.

![Embedded Pareto Frontier](assets/fig_pareto_embedded.png)

## Four Architectural Tiers

| Tier | Stripped Binary | Cold `dlopen` | Peak RSS | SQL Coverage | Geomean Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: KairnSDB-Micro** (C++20 SIMD) | **0.085 MB (87 KB)** | **0.44 ms** | **44.2 MB** | 100% SPJGA (200/200) | 6.10× (max 39.4×) |
| **Tier 2: DataFusion-Lite** (Rust C-ABI) | **13.48 MB** *(−81.9%)* | 1.90 ms | 434.1 MB | **34/34 (100%)** | **24.76×** (max 710.1×) |
| **Tier 3: DuckDB 2.0** (C++ C-ABI) | 55.73 MB | 7.84 ms | 437.8 MB | **34/34 (100%)** | 22.72× (max 672.5×) |
| **Tier 4: KairnSDB-Hybrid** *(Recommended)* | **0.085 MB** *(+lazy 13.5 MB)* | **0.44 ms** | **44.2 MB** *(base)* | **34/34 (100%)** | **24.76×** |

### Why `KairnSDB-Hybrid` Wins on Edge Hardware
- **Instant Startup & Tiny Base Footprint**: Ships the **87 KB** dependency-free `KairnSDB-Micro` engine compiled-in for single-table filters, projections, and `GROUP BY` aggregations (**0.44 ms** cold-start, **44.2 MB** peak RSS).
- **On-Demand Full Analytical SQL**: Lazily `dlopen`s the **13.48 MB** `DataFusion-Lite` plugin (shrunk **−81.9%** from 74.58 MB via `opt-level="z"`, thin LTO, `panic="abort"`, and symbol stripping) only when a complex multi-way join or window query arrives.

## Cross-Compiling for 64-Bit Raspberry Pi OS (`aarch64`)

Use the included CMake cross-compilation toolchain (`cmake/toolchain-rpi-aarch64.cmake`) targeting `armv8-a+crc+simd`:

```bash
cmake -B build-rpi -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-rpi-aarch64.cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-rpi --target sqlite_ltap kairn_micro
```
