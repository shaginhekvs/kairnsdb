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
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "arrow_c_data.h"
#include "ltap_allocator.hpp"
#include "sqlite_olap_plugin.h"

namespace {

// Fused Metal compute shaders using 128-bit coalesced vector loads (float4 / long2)
// to saturate Apple Silicon's 200 GB/s UMA LPDDR5 bandwidth over persistent 16 KB-aligned L1 segments.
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

// Fixed-point INT64 decimal filter + revenue sum (exact 64-bit integer arithmetic,
// avoiding MSL's lack of hardware FP64 while preserving SQLite exact decimal semantics).
struct Int64DecimalParams {
  uint count2;
  long qty_upper;
  long disc_lo;
  long disc_hi;
};

kernel void fused_filter_int64_decimal_agg(
    device const long2* price_cents [[buffer(0)]],
    device const long2* disc_bp     [[buffer(1)]],
    device const long2* qty_milli   [[buffer(2)]],
    constant Int64DecimalParams& p  [[buffer(3)]],
    device long* partial_sums       [[buffer(4)]],
    device uint* partial_counts     [[buffer(5)]],
    uint tid   [[thread_position_in_grid]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint gid   [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]) {
  threadgroup long s_sum[256];
  threadgroup uint s_cnt[256];

  long local_sum = 0;
  uint local_cnt = 0;

  uint stride = tg_sz * 512;
  for (uint i = tid; i < p.count2; i += stride) {
    long2 q = qty_milli[i];
    long2 d = disc_bp[i];
    long2 pr = price_cents[i];
    if (q.x < p.qty_upper && d.x >= p.disc_lo && d.x <= p.disc_hi) {
      local_sum += pr.x * d.x;
      local_cnt += 1;
    }
    if (q.y < p.qty_upper && d.y >= p.disc_lo && d.y <= p.disc_hi) {
      local_sum += pr.y * d.y;
      local_cnt += 1;
    }
  }

  s_sum[ltid] = local_sum;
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

// High-occupancy radix hash GROUP BY aggregation (up to 64 radix buckets).
// Uses 256 threads/threadgroup with zero threadgroup-SRAM pressure via per-threadgroup
// device-local atomic accumulators (zero cross-threadgroup contention).
struct RadixGroupByParams {
  uint count;
  uint num_buckets;  // <= 64, power of 2
  uint bucket_mask;
  uint num_groups;
};

kernel void radix_hash_groupby_int64(
    device const uint* keys         [[buffer(0)]],
    device const long* vals         [[buffer(1)]],
    constant RadixGroupByParams& p  [[buffer(2)]],
    device atomic_uint* partial_lo  [[buffer(3)]],  // [num_groups * num_buckets]
    device atomic_uint* partial_hi  [[buffer(4)]],  // [num_groups * num_buckets]
    device atomic_uint* partial_cnt [[buffer(5)]],  // [num_groups * num_buckets]
    uint tid   [[thread_position_in_grid]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint gid   [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]) {
  uint base = gid * p.num_buckets;
  if (ltid < p.num_buckets) {
    atomic_store_explicit(&partial_lo[base + ltid], 0u, memory_order_relaxed);
    atomic_store_explicit(&partial_hi[base + ltid], 0u, memory_order_relaxed);
    atomic_store_explicit(&partial_cnt[base + ltid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_device);

  uint stride = tg_sz * p.num_groups;
  for (uint i = tid; i < p.count; i += stride) {
    uint b = base + (keys[i] & p.bucket_mask);
    ulong v = as_type<ulong>(vals[i]);
    uint vlo = uint(v & 0xFFFFFFFFul);
    uint vhi = uint(v >> 32);
    atomic_fetch_add_explicit(&partial_cnt[b], 1u, memory_order_relaxed);
    uint prev_lo = atomic_fetch_add_explicit(&partial_lo[b], vlo, memory_order_relaxed);
    uint carry = (prev_lo + vlo < prev_lo) ? 1u : 0u;
    if (vhi + carry != 0u) {
      atomic_fetch_add_explicit(&partial_hi[b], vhi + carry, memory_order_relaxed);
    }
  }
}
)MSL";

struct CachedBufferKey {
  const void* ptr;
  size_t aligned_bytes;
  bool operator==(const CachedBufferKey& o) const {
    return ptr == o.ptr && aligned_bytes == o.aligned_bytes;
  }
};

struct CachedBufferHash {
  size_t operator()(const CachedBufferKey& k) const {
    return std::hash<const void*>()(k.ptr) ^ (std::hash<size_t>()(k.aligned_bytes) << 1);
  }
};

// Roofline-calibrated Metal vs. CPU SIMD execution engine with persistent L1 MTLBuffer cache
struct MetalSimdEngine {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> fused_agg_pso = nil;
  id<MTLComputePipelineState> int64_agg_pso = nil;
  id<MTLComputePipelineState> radix_gb_pso = nil;
  bool metal_ready = false;

  // Pre-allocated scratch output buffers (zero per-call allocation on hot path)
  static constexpr uint32_t kNumGroups = 512;
  static constexpr uint32_t kRadixGroups = 512;
  static constexpr uint32_t kMaxRadixBuckets = 64;
  id<MTLBuffer> scratch_f32_sums = nil;
  id<MTLBuffer> scratch_i64_sums = nil;
  id<MTLBuffer> scratch_cnts = nil;
  id<MTLBuffer> scratch_radix_lo = nil;
  id<MTLBuffer> scratch_radix_hi = nil;
  id<MTLBuffer> scratch_radix_cnts = nil;

  // Persistent L1 segment MTLBuffer cache (eliminates per-call IOKit GPU page-table pinning)
  mutable std::mutex cache_mu;
  mutable std::unordered_map<CachedBufferKey, id<MTLBuffer>, CachedBufferHash> persistent_cache;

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
        if (!lib) {
          fprintf(stderr, "[metal_simd] MSL compile error: %s\n",
                  err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        if (lib) {
          id<MTLFunction> fn1 = [lib newFunctionWithName:@"fused_filter_revenue_agg"];
          id<MTLFunction> fn2 = [lib newFunctionWithName:@"fused_filter_int64_decimal_agg"];
          id<MTLFunction> fn3 = [lib newFunctionWithName:@"radix_hash_groupby_int64"];
          if (fn1) {
            err = nil;
            fused_agg_pso = [device newComputePipelineStateWithFunction:fn1 error:&err];
            if (!fused_agg_pso) fprintf(stderr, "[metal_simd] fn1 PSO error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
          }
          if (fn2) {
            err = nil;
            int64_agg_pso = [device newComputePipelineStateWithFunction:fn2 error:&err];
            if (!int64_agg_pso) fprintf(stderr, "[metal_simd] fn2 PSO error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
          }
          if (fn3) {
            err = nil;
            radix_gb_pso = [device newComputePipelineStateWithFunction:fn3 error:&err];
            if (!radix_gb_pso) fprintf(stderr, "[metal_simd] fn3 PSO error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
          }
          if (fused_agg_pso && int64_agg_pso && radix_gb_pso) {
            scratch_f32_sums = [device newBufferWithLength:kNumGroups * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
            scratch_i64_sums = [device newBufferWithLength:kNumGroups * sizeof(int64_t)
                                                   options:MTLResourceStorageModeShared];
            scratch_cnts = [device newBufferWithLength:kNumGroups * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
            scratch_radix_lo = [device newBufferWithLength:kRadixGroups * kMaxRadixBuckets * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
            scratch_radix_hi = [device newBufferWithLength:kRadixGroups * kMaxRadixBuckets * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
            scratch_radix_cnts = [device newBufferWithLength:kRadixGroups * kMaxRadixBuckets * sizeof(uint32_t)
                                                     options:MTLResourceStorageModeShared];
            metal_ready = (scratch_f32_sums && scratch_i64_sums && scratch_cnts &&
                           scratch_radix_lo && scratch_radix_hi && scratch_radix_cnts);
          }
        }
      }
    }
  }

  id<MTLBuffer> get_or_pin_buffer(const void* ptr, size_t raw_bytes, bool persistent,
                                  bool& out_zero_copy) const {
    size_t aligned_bytes = (raw_bytes + ltap::kPageAlign - 1) & ~(ltap::kPageAlign - 1);
    bool aligned = (reinterpret_cast<uintptr_t>(ptr) % ltap::kPageAlign) == 0;
    out_zero_copy = aligned;

    if (persistent && aligned) {
      std::lock_guard<std::mutex> lk(cache_mu);
      CachedBufferKey key{ptr, aligned_bytes};
      auto it = persistent_cache.find(key);
      if (it != persistent_cache.end()) {
        return it->second;
      }
      id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                    length:aligned_bytes
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
      if (buf) persistent_cache.emplace(key, buf);
      return buf;
    }
    if (aligned) {
      return [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                       length:aligned_bytes
                                      options:MTLResourceStorageModeShared
                                  deallocator:nil];
    }
    return [device newBufferWithBytes:ptr length:raw_bytes options:MTLResourceStorageModeShared];
  }

  void evict_buffer(const void* ptr) const {
    std::lock_guard<std::mutex> lk(cache_mu);
    for (auto it = persistent_cache.begin(); it != persistent_cache.end();) {
      if (it->first.ptr == ptr) {
        it = persistent_cache.erase(it);
      } else {
        ++it;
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

  // Hardware-aware CPU SIMD path (ARM NEON FP32 4-wide on Apple Silicon / scalar fallback)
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

  // Zero-copy Apple Metal UMA path (per-call or persistent cached MTLBuffer)
  bool run_metal_uma_filter_agg(const float* price, const float* disc, const float* qty,
                                size_t n, float qty_upper, float disc_lo, float disc_hi,
                                bool persistent, double& out_sum, uint64_t& out_cnt,
                                bool& used_zero_copy) const {
    if (!metal_ready || n == 0) return false;
    @autoreleasepool {
      size_t raw_bytes = n * sizeof(float);
      bool z1 = false, z2 = false, z3 = false;
      id<MTLBuffer> b_price = get_or_pin_buffer(price, raw_bytes, persistent, z1);
      id<MTLBuffer> b_disc = get_or_pin_buffer(disc, raw_bytes, persistent, z2);
      id<MTLBuffer> b_qty = get_or_pin_buffer(qty, raw_bytes, persistent, z3);
      used_zero_copy = (z1 && z2 && z3);
      if (!b_price || !b_disc || !b_qty) return false;

      const uint32_t tg_size = 256;
      struct { uint32_t count4; float qty_upper; float disc_lo; float disc_hi; } params{
          static_cast<uint32_t>(n / 4), qty_upper, disc_lo, disc_hi};

      id<MTLBuffer> b_sums = persistent
          ? scratch_f32_sums
          : [device newBufferWithLength:kNumGroups * sizeof(float)
                                options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_cnts = persistent
          ? scratch_cnts
          : [device newBufferWithLength:kNumGroups * sizeof(uint32_t)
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
      [enc dispatchThreadgroups:MTLSizeMake(kNumGroups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      const float* ps = static_cast<const float*>(b_sums.contents);
      const uint32_t* pc = static_cast<const uint32_t*>(b_cnts.contents);
      double total_sum = 0.0;
      uint64_t total_cnt = 0;
      for (uint32_t g = 0; g < kNumGroups; ++g) {
        total_sum += static_cast<double>(ps[g]);
        total_cnt += pc[g];
      }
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

  // CPU exact fixed-point INT64 decimal filter-agg
  void run_cpu_int64_decimal_agg(const int64_t* price, const int64_t* disc, const int64_t* qty,
                                 size_t n, int64_t qty_upper, int64_t disc_lo, int64_t disc_hi,
                                 int64_t& out_sum, uint64_t& out_cnt) const {
    int64_t sum = 0;
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
      if (qty[i] < qty_upper && disc[i] >= disc_lo && disc[i] <= disc_hi) {
        sum += price[i] * disc[i];
        ++cnt;
      }
    }
    out_sum = sum;
    out_cnt = cnt;
  }

  // Persistent Metal UMA exact fixed-point INT64 decimal filter-agg
  bool run_metal_int64_decimal_agg(const int64_t* price, const int64_t* disc, const int64_t* qty,
                                   size_t n, int64_t qty_upper, int64_t disc_lo, int64_t disc_hi,
                                   int64_t& out_sum, uint64_t& out_cnt, bool& used_zero_copy) const {
    if (!metal_ready || n == 0) return false;
    @autoreleasepool {
      size_t raw_bytes = n * sizeof(int64_t);
      bool z1 = false, z2 = false, z3 = false;
      id<MTLBuffer> b_price = get_or_pin_buffer(price, raw_bytes, true, z1);
      id<MTLBuffer> b_disc = get_or_pin_buffer(disc, raw_bytes, true, z2);
      id<MTLBuffer> b_qty = get_or_pin_buffer(qty, raw_bytes, true, z3);
      used_zero_copy = (z1 && z2 && z3);
      if (!b_price || !b_disc || !b_qty) return false;

      struct alignas(8) {
        uint32_t count2;
        uint32_t pad;
        int64_t qty_upper;
        int64_t disc_lo;
        int64_t disc_hi;
      } params{static_cast<uint32_t>(n / 2), 0, qty_upper, disc_lo, disc_hi};

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:int64_agg_pso];
      [enc setBuffer:b_price offset:0 atIndex:0];
      [enc setBuffer:b_disc offset:0 atIndex:1];
      [enc setBuffer:b_qty offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc setBuffer:scratch_i64_sums offset:0 atIndex:4];
      [enc setBuffer:scratch_cnts offset:0 atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(kNumGroups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      const int64_t* ps = static_cast<const int64_t*>(scratch_i64_sums.contents);
      const uint32_t* pc = static_cast<const uint32_t*>(scratch_cnts.contents);
      int64_t total_sum = 0;
      uint64_t total_cnt = 0;
      for (uint32_t g = 0; g < kNumGroups; ++g) {
        total_sum += ps[g];
        total_cnt += pc[g];
      }
      for (size_t i = (n / 2) * 2; i < n; ++i) {
        if (qty[i] < qty_upper && disc[i] >= disc_lo && disc[i] <= disc_hi) {
          total_sum += price[i] * disc[i];
          ++total_cnt;
        }
      }
      out_sum = total_sum;
      out_cnt = total_cnt;
      return true;
    }
  }

  // CPU radix hash GROUP BY baseline
  void run_cpu_radix_groupby(const uint32_t* keys, const int64_t* vals, size_t n,
                             uint32_t num_buckets, int64_t* out_sums, uint64_t* out_cnts) const {
    uint32_t mask = num_buckets - 1;
    std::memset(out_sums, 0, num_buckets * sizeof(int64_t));
    std::memset(out_cnts, 0, num_buckets * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
      uint32_t b = keys[i] & mask;
      out_sums[b] += vals[i];
      out_cnts[b] += 1;
    }
  }

  // Persistent Metal UMA radix hash GROUP BY
  bool run_metal_radix_groupby(const uint32_t* keys, const int64_t* vals, size_t n,
                               uint32_t num_buckets, int64_t* out_sums, uint64_t* out_cnts,
                               bool& used_zero_copy) const {
    if (!metal_ready || n == 0 || num_buckets == 0 || num_buckets > kMaxRadixBuckets ||
        (num_buckets & (num_buckets - 1)) != 0) {
      return false;
    }
    @autoreleasepool {
      bool z1 = false, z2 = false;
      id<MTLBuffer> b_keys = get_or_pin_buffer(keys, n * sizeof(uint32_t), true, z1);
      id<MTLBuffer> b_vals = get_or_pin_buffer(vals, n * sizeof(int64_t), true, z2);
      used_zero_copy = (z1 && z2);
      if (!b_keys || !b_vals) return false;

      struct { uint32_t count; uint32_t num_buckets; uint32_t bucket_mask; uint32_t num_groups; } params{
          static_cast<uint32_t>(n), num_buckets, num_buckets - 1, kRadixGroups};

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:radix_gb_pso];
      [enc setBuffer:b_keys offset:0 atIndex:0];
      [enc setBuffer:b_vals offset:0 atIndex:1];
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      [enc setBuffer:scratch_radix_lo offset:0 atIndex:3];
      [enc setBuffer:scratch_radix_hi offset:0 atIndex:4];
      [enc setBuffer:scratch_radix_cnts offset:0 atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(kRadixGroups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      std::memset(out_sums, 0, num_buckets * sizeof(int64_t));
      std::memset(out_cnts, 0, num_buckets * sizeof(uint64_t));
      const uint32_t* plo = static_cast<const uint32_t*>(scratch_radix_lo.contents);
      const uint32_t* phi = static_cast<const uint32_t*>(scratch_radix_hi.contents);
      const uint32_t* pc = static_cast<const uint32_t*>(scratch_radix_cnts.contents);
      for (uint32_t g = 0; g < kRadixGroups; ++g) {
        const uint32_t base = g * num_buckets;
        for (uint32_t b = 0; b < num_buckets; ++b) {
          uint64_t combined = (static_cast<uint64_t>(phi[base + b]) << 32) |
                              static_cast<uint64_t>(plo[base + b]);
          out_sums[b] += static_cast<int64_t>(combined);
          out_cnts[b] += pc[base + b];
        }
      }
      return true;
    }
  }
};

static MetalSimdEngine& global_metal_engine() {
  static MetalSimdEngine eng;
  return eng;
}

// Public C benchmark helpers exported from libltap_metal_simd.dylib
extern "C" void ltap_metal_evict_buffer(const void* ptr) {
  global_metal_engine().evict_buffer(ptr);
}

extern "C" int ltap_metal_benchmark_filter_agg(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi, int force_mode,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_used_metal,
    int* out_zero_copy) {
  auto& eng = global_metal_engine();
  bool use_metal = (force_mode == 1)
                       ? eng.metal_ready
                       : ((force_mode == 0) ? false : eng.should_dispatch_metal(n, n * 3 * sizeof(float)));
  auto t0 = std::chrono::steady_clock::now();
  bool zc = false;
  if (use_metal) {
    eng.run_metal_uma_filter_agg(price, disc, qty, n, qty_upper, disc_lo, disc_hi,
                                 /*persistent=*/false, *out_sum, *out_cnt, zc);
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

extern "C" int ltap_metal_benchmark_filter_agg_persistent(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_zero_copy) {
  auto& eng = global_metal_engine();
  auto t0 = std::chrono::steady_clock::now();
  bool zc = false;
  eng.run_metal_uma_filter_agg(price, disc, qty, n, qty_upper, disc_lo, disc_hi,
                               /*persistent=*/true, *out_sum, *out_cnt, zc);
  double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  if (out_ms) *out_ms = ms;
  if (out_zero_copy) *out_zero_copy = zc ? 1 : 0;
  return 0;
}

extern "C" int ltap_metal_benchmark_int64_decimal(
    const int64_t* price, const int64_t* disc, const int64_t* qty, size_t n,
    int64_t qty_upper, int64_t disc_lo, int64_t disc_hi, int use_metal,
    int64_t* out_sum, uint64_t* out_cnt, double* out_ms, int* out_zero_copy) {
  auto& eng = global_metal_engine();
  auto t0 = std::chrono::steady_clock::now();
  bool zc = false;
  if (use_metal && eng.metal_ready) {
    eng.run_metal_int64_decimal_agg(price, disc, qty, n, qty_upper, disc_lo, disc_hi,
                                    *out_sum, *out_cnt, zc);
  } else {
    eng.run_cpu_int64_decimal_agg(price, disc, qty, n, qty_upper, disc_lo, disc_hi,
                                  *out_sum, *out_cnt);
  }
  double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  if (out_ms) *out_ms = ms;
  if (out_zero_copy) *out_zero_copy = zc ? 1 : 0;
  return 0;
}

extern "C" int ltap_metal_benchmark_radix_groupby(
    const uint32_t* keys, const int64_t* vals, size_t n, uint32_t num_buckets,
    int use_metal, int64_t* out_sums, uint64_t* out_cnts, double* out_ms,
    int* out_zero_copy) {
  auto& eng = global_metal_engine();
  auto t0 = std::chrono::steady_clock::now();
  bool zc = false;
  if (use_metal && eng.metal_ready) {
    eng.run_metal_radix_groupby(keys, vals, n, num_buckets, out_sums, out_cnts, zc);
  } else {
    eng.run_cpu_radix_groupby(keys, vals, n, num_buckets, out_sums, out_cnts);
  }
  double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  if (out_ms) *out_ms = ms;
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
