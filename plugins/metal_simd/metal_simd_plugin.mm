#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "arrow_c_data.h"
#include "ltap_allocator.hpp"
#include "sqlite_olap_plugin.h"

namespace {

// Fused Metal compute shader using 128-bit float4 coalesced vector loads to saturate
// Apple Silicon's 200 GB/s UMA LPDDR5 bandwidth. Zero-copy over 16 KB page-aligned L1 segments!
static NSString* const kMetalKernelSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FilterAggParams {
  uint count4;
  float qty_upper;
  float disc_lo;
  float disc_hi;
};

kernel void fused_filter_revenue_agg(
    device const float4* price    [[buffer(0)]],
    device const float4* discount [[buffer(1)]],
    device const float4* qty      [[buffer(2)]],
    constant FilterAggParams& p   [[buffer(3)]],
    device float* partial_sums    [[buffer(4)]],
    device uint*  partial_counts  [[buffer(5)]],
    uint tid   [[thread_position_in_grid]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint gid   [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]) {
  threadgroup float s_sum[256];
  threadgroup uint  s_cnt[256];

  float4 local_sum = float4(0.0f);
  uint   local_cnt = 0;

  uint stride = tg_sz * 512;
  for (uint i = tid; i < p.count4; i += stride) {
    float4 q = qty[i];
    float4 d = discount[i];
    float4 pr = price[i];
    bool4 m = (q < p.qty_upper) & (d >= p.disc_lo) & (d <= p.disc_hi);
    local_sum += select(float4(0.0f), pr * d, m);
    local_cnt += uint(m.x) + uint(m.y) + uint(m.z) + uint(m.w);
  }

  s_sum[ltid] = local_sum.x + local_sum.y + local_sum.z + local_sum.w;
  s_cnt[ltid] = local_cnt;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s = tg_sz / 2; s > 0; s >>= 1) {
    if (ltid < s) {
      s_sum[ltid] += s_sum[ltid + s];
      s_cnt[ltid] += s_cnt[ltid + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ltid == 0) {
    partial_sums[gid] = s_sum[0];
    partial_counts[gid] = s_cnt[0];
  }
}
)MSL";

// Roofline-calibrated Metal vs. CPU SIMD execution engine
struct MetalSimdEngine {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> fused_agg_pso = nil;
  bool metal_ready = false;

  // Empirical M1 Pro roofline constants
  double gpu_bw_gbps = 180.0;
  double cpu_bw_gbps = 95.0;
  double metal_dispatch_us = 150.0;

  MetalSimdEngine() {
    @autoreleasepool {
      device = MTLCreateSystemDefaultDevice();
      if (device && device.hasUnifiedMemory) {
        queue = [device newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kMetalKernelSource options:nil error:&err];
        if (lib) {
          id<MTLFunction> fn = [lib newFunctionWithName:@"fused_filter_revenue_agg"];
          if (fn) {
            fused_agg_pso = [device newComputePipelineStateWithFunction:fn error:&err];
            metal_ready = (fused_agg_pso != nil);
          }
        }
      }
    }
  }

  // Roofline cost model: offload to Metal iff T_metal < 0.85 * T_simd
  bool should_dispatch_metal(size_t n_rows, size_t bytes_touched) const {
    if (!metal_ready || n_rows < 2000000) return false;
    double t_metal_us = metal_dispatch_us + (static_cast<double>(bytes_touched) / (gpu_bw_gbps * 1e3));
    double t_simd_us = static_cast<double>(bytes_touched) / (cpu_bw_gbps * 1e3);
    return t_metal_us < 0.85 * t_simd_us;
  }

  // Hardware-aware CPU SIMD path (ARM NEON FP32 4-wide on Apple Silicon / AVX2 on x86_64)
  void run_cpu_simd_filter_agg(const float* price, const float* disc, const float* qty,
                               size_t n, float qty_upper, float disc_lo, float disc_hi,
                               double& out_sum, uint64_t& out_cnt) const {
    double sum = 0.0;
    uint64_t cnt = 0;
#if defined(__aarch64__)
    float32x4_t v_qmax = vdupq_n_f32(qty_upper);
    float32x4_t v_dlo = vdupq_n_f32(disc_lo);
    float32x4_t v_dhi = vdupq_n_f32(disc_hi);
    float32x4_t v_acc = vdupq_n_f32(0.0f);
    uint32x4_t v_cnt = vdupq_n_u32(0);
    uint32x4_t v_one = vdupq_n_u32(1);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
      float32x4_t vq = vld1q_f32(qty + i);
      float32x4_t vd = vld1q_f32(disc + i);
      float32x4_t vp = vld1q_f32(price + i);
      uint32x4_t m1 = vcltq_f32(vq, v_qmax);
      uint32x4_t m2 = vcgeq_f32(vd, v_dlo);
      uint32x4_t m3 = vcleq_f32(vd, v_dhi);
      uint32x4_t m = vandq_u32(vandq_u32(m1, m2), m3);
      v_cnt = vaddq_u32(v_cnt, vandq_u32(m, v_one));
      float32x4_t prod = vmulq_f32(vp, vd);
      float32x4_t masked = vbslq_f32(m, prod, vdupq_n_f32(0.0f));
      v_acc = vaddq_f32(v_acc, masked);
    }
    sum = static_cast<double>(vaddvq_f32(v_acc));
    cnt = static_cast<uint64_t>(vaddvq_u32(v_cnt));
    for (; i < n; ++i) {
      if (qty[i] < qty_upper && disc[i] >= disc_lo && disc[i] <= disc_hi) {
        sum += static_cast<double>(price[i] * disc[i]);
        ++cnt;
      }
    }
#else
    for (size_t i = 0; i < n; ++i) {
      if (qty[i] < qty_upper && disc[i] >= disc_lo && disc[i] <= disc_hi) {
        sum += static_cast<double>(price[i] * disc[i]);
        ++cnt;
      }
    }
#endif
    out_sum = sum;
    out_cnt = cnt;
  }

  // Zero-copy Apple Metal UMA path (16 KB page-aligned Arrow buffers -> newBufferWithBytesNoCopy)
  bool run_metal_uma_filter_agg(const float* price, const float* disc, const float* qty,
                                size_t n, float qty_upper, float disc_lo, float disc_hi,
                                double& out_sum, uint64_t& out_cnt, bool& used_zero_copy) const {
    if (!metal_ready || n == 0) return false;
    @autoreleasepool {
      size_t raw_bytes = n * sizeof(float);
      size_t aligned_bytes = (raw_bytes + ltap::kPageAlign - 1) & ~(ltap::kPageAlign - 1);
      bool aligned = ((reinterpret_cast<uintptr_t>(price) % ltap::kPageAlign) == 0) &&
                     ((reinterpret_cast<uintptr_t>(disc) % ltap::kPageAlign) == 0) &&
                     ((reinterpret_cast<uintptr_t>(qty) % ltap::kPageAlign) == 0);
      used_zero_copy = aligned;

      id<MTLBuffer> b_price = aligned
          ? [device newBufferWithBytesNoCopy:const_cast<float*>(price)
                                      length:aligned_bytes
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil]
          : [device newBufferWithBytes:price length:raw_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_disc = aligned
          ? [device newBufferWithBytesNoCopy:const_cast<float*>(disc)
                                      length:aligned_bytes
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil]
          : [device newBufferWithBytes:disc length:raw_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_qty = aligned
          ? [device newBufferWithBytesNoCopy:const_cast<float*>(qty)
                                      length:aligned_bytes
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil]
          : [device newBufferWithBytes:qty length:raw_bytes options:MTLResourceStorageModeShared];

      if (!b_price || !b_disc || !b_qty) return false;

      const uint32_t num_groups = 512;
      const uint32_t tg_size = 256;
      struct { uint32_t count4; float qty_upper; float disc_lo; float disc_hi; } params{
          static_cast<uint32_t>(n / 4), qty_upper, disc_lo, disc_hi};

      id<MTLBuffer> b_sums = [device newBufferWithLength:num_groups * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_cnts = [device newBufferWithLength:num_groups * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:fused_agg_pso];
      [enc setBuffer:b_price offset:0 atIndex:0];
      [enc setBuffer:b_disc offset:0 atIndex:1];
      [enc setBuffer:b_qty offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc setBuffer:b_sums offset:0 atIndex:4];
      [enc setBuffer:b_cnts offset:0 atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      const float* ps = static_cast<const float*>(b_sums.contents);
      const uint32_t* pc = static_cast<const uint32_t*>(b_cnts.contents);
      double total_sum = 0.0;
      uint64_t total_cnt = 0;
      for (uint32_t g = 0; g < num_groups; ++g) {
        total_sum += static_cast<double>(ps[g]);
        total_cnt += pc[g];
      }
      // Handle tail < 4 elements
      for (size_t i = (n / 4) * 4; i < n; ++i) {
        if (qty[i] < qty_upper && disc[i] >= disc_lo && disc[i] <= disc_hi) {
          total_sum += static_cast<double>(price[i] * disc[i]);
          ++total_cnt;
        }
      }
      out_sum = total_sum;
      out_cnt = total_cnt;
      return true;
    }
  }
};

// Public C benchmark helper exported from libltap_metal_simd.dylib for direct roofline testing
extern "C" int ltap_metal_benchmark_filter_agg(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi, int force_mode,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_used_metal,
    int* out_zero_copy) {
  static MetalSimdEngine eng;
  bool use_metal = (force_mode == 1)
                       ? eng.metal_ready
                       : ((force_mode == 0) ? false : eng.should_dispatch_metal(n, n * 3 * sizeof(float)));
  auto t0 = std::chrono::steady_clock::now();
  bool zc = false;
  if (use_metal) {
    eng.run_metal_uma_filter_agg(price, disc, qty, n, qty_upper, disc_lo, disc_hi,
                                 *out_sum, *out_cnt, zc);
  } else {
    eng.run_cpu_simd_filter_agg(price, disc, qty, n, qty_upper, disc_lo, disc_hi,
                                *out_sum, *out_cnt);
  }
  double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  if (out_ms) *out_ms = ms;
  if (out_used_metal) *out_used_metal = use_metal ? 1 : 0;
  if (out_zero_copy) *out_zero_copy = zc ? 1 : 0;
  return 0;
}

static const char* const kMetalUris[] = {"urn:sqlite:semantics:v1"};

OlapCapabilities metal_get_capabilities(void*) {
  OlapCapabilities c{};
  c.abi_version = SQLITE_LTAP_PLUGIN_ABI_VERSION;
  c.engine_name = "metal-uma-simd-cpp";
  c.capability_flags = LTAP_CAP_GPU_METAL_UMA | LTAP_CAP_SIMD_NATIVE | LTAP_CAP_SQLITE_SEM_V1;
  c.supported_extension_uris = kMetalUris;
  c.num_extension_uris = 1;
  return c;
}

void metal_destroy_engine(void* p) { delete static_cast<MetalSimdEngine*>(p); }

}  // namespace

extern "C" int sqlite_ltap_plugin_init(const char*, void** out_engine,
                                       OlapEngineVTable* out_vtable) {
  auto* eng = new MetalSimdEngine();
  *out_engine = eng;
  std::memset(out_vtable, 0, sizeof(*out_vtable));
  out_vtable->get_capabilities = metal_get_capabilities;
  out_vtable->destroy_engine = metal_destroy_engine;
  return 0;
}
