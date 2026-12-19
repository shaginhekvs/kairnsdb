# GPU, SIMD & Accelerator Execution

KairnSDB's core architecture runs portably on any CPU via vectorized SIMD (AVX2/AVX-512 on x86_64, NEON on ARM64). Through Plane 2's `OlapEngineVTable` C-ABI and page-aligned Apache Arrow buffers, KairnSDB also supports optional hardware-accelerator backends—including GPUs (Apple Metal UMA, CUDA, Vulkan) and emerging NPUs (Apple Neural Engine / CoreML, ONNX NPU).

![Hardware Roofline and Persistent Metal UMA](assets/fig_hardware_roofline.png)

## Optional Apple Silicon Metal UMA Backend (`plugins/metal_simd/`)

On Apple Silicon (Unified Memory Architecture), CPU and GPU share physical LPDDR5 RAM. Aligning Arrow buffers to macOS's 16 KB virtual-memory page size enables zero-copy GPU wrapping via `newBufferWithBytesNoCopy`.

### Key Finding: Persistent L1 `MTLBuffer` Pinning

Our evaluation on Apple M1 Pro (16 GB UMA) revealed a critical systems insight:
- **Per-call `newBufferWithBytesNoCopy`** avoids `memcpy` but still triggers macOS IOKit GPU page-table pinning on every dispatch, capping FP32 scan bandwidth at **37.5–38.6 GB/s**—slower than single-core ARM NEON (**45–48.3 GB/s**).
- **Persistent L1 `MTLBuffer` caching** pins immutable L1 segments once at compaction time and reuses pre-allocated scratch buffers, jumping throughput to **106.2–106.6 GB/s**—crossing over ARM NEON at **2M rows** and running **2.20×–2.30× faster than NEON** (**2.77×–3.52×** faster than per-call Metal).

### Exact 64-Bit Integer & Radix Hash `GROUP BY` Metal Kernels

Because Metal Shading Language (MSL) lacks hardware FP64 (`double`), KairnSDB implements exact 64-bit integer compute shaders that preserve SQLite's exact numeric semantics:

| Kernel (32M Rows, Apple M1 Pro) | CPU Baseline | Persistent Metal UMA | Speedup | Parity |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Coalesced `float4` Filter-Agg | 7.94 ms (48.3 GB/s) | **3.60 ms (106.6 GB/s)** | **2.20×** *(2.30× at 16M)* | Exact |
| Exact Fixed-Point `INT64` Decimal Filter-Agg | 35.86 ms (21.4 GB/s) | **7.74 ms (99.2 GB/s)** | **4.63×** | Bit-for-bit exact |
| 64-Bucket Radix Hash `GROUP BY` | 20.25 ms (19.0 GB/s) | **12.44 ms (30.9 GB/s)** | **1.63×** | Exact (64/64 buckets) |

## Extending to CUDA, Vulkan, or NPU Backends

Because `OlapEngineVTable` exchanges only Substrait plans and standard Arrow streams, adding a new accelerator plugin requires zero changes to KairnSDB's core:
- **Discrete GPUs (CUDA / ROCm / Vulkan)**: Stream L1 Arrow batches into pinned host/device buffers (similar to Sirius / `libcudf`) and advertise `LTAP_CAP_*` capabilities.
- **NPUs (Apple Neural Engine / ONNX NPU)**: Expose vector similarity, embedding projection, or quantized neural scoring operators over Arrow float/int8 tensors for hybrid SQL + local AI queries.
