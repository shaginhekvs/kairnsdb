#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "ltap_allocator.hpp"
#include "ltap_storage.hpp"

extern "C" void ltap_metal_evict_buffer(const void* ptr);

extern "C" int ltap_metal_benchmark_filter_agg(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi, int force_mode,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_used_metal,
    int* out_zero_copy);

extern "C" int ltap_metal_benchmark_filter_agg_persistent(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_zero_copy);

extern "C" int ltap_metal_benchmark_int64_decimal(
    const int64_t* price, const int64_t* disc, const int64_t* qty, size_t n,
    int64_t qty_upper, int64_t disc_lo, int64_t disc_hi, int use_metal,
    int64_t* out_sum, uint64_t* out_cnt, double* out_ms, int* out_zero_copy);

extern "C" int ltap_metal_benchmark_radix_groupby(
    const uint32_t* keys, const int64_t* vals, size_t n, uint32_t num_buckets,
    int use_metal, int64_t* out_sums, uint64_t* out_cnts, double* out_ms,
    int* out_zero_copy);

using namespace ltap;

int main(int argc, char** argv) {
  std::string out_json = (argc > 1)
      ? argv[1]
      : "/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/hardware_results.json";

  MemoryPool pool(3ULL * 1024 * 1024 * 1024);
  std::vector<size_t> sizes = {100'000, 500'000, 1'000'000, 2'000'000,
                               4'000'000, 8'000'000, 16'000'000, 32'000'000};
  std::ofstream jf(out_json);
  jf << "{\n  \"metal_vs_simd_sweep\": [\n";

  // 1. FP32 Filter-Agg: ARM NEON vs Per-Call Metal UMA vs Persistent L1 Metal UMA
  for (size_t idx = 0; idx < sizes.size(); ++idx) {
    size_t n = sizes[idx];
    auto* price = static_cast<float*>(pool.allocate_aligned(n * sizeof(float), kPageAlign));
    auto* disc = static_cast<float*>(pool.allocate_aligned(n * sizeof(float), kPageAlign));
    auto* qty = static_cast<float*>(pool.allocate_aligned(n * sizeof(float), kPageAlign));
    for (size_t i = 0; i < n; ++i) {
      price[i] = 10.0f + static_cast<float>(i % 100);
      disc[i] = 0.01f * static_cast<float>(i % 10);
      qty[i] = static_cast<float>(i % 50);
    }

    // Warmup all three paths (also pins persistent MTLBuffer once, like L1 compaction)
    double s0 = 0, s1 = 0, s2 = 0, ms_tmp = 0;
    uint64_t c0 = 0, c1 = 0, c2 = 0;
    int um = 0, zc = 0, pzc = 0;
    ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 0, &s0, &c0, &ms_tmp, &um, &zc);
    ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 1, &s1, &c1, &ms_tmp, &um, &zc);
    ltap_metal_benchmark_filter_agg_persistent(price, disc, qty, n, 24.0f, 0.05f, 0.07f, &s2, &c2, &ms_tmp, &pzc);
    assert(c0 == c1 && c0 == c2);

    std::vector<double> t_simd(7), t_metal(7), t_persist(7);
    int metal_zc = 0;
    for (int r = 0; r < 7; ++r) {
      ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 0, &s0, &c0, &t_simd[r], &um, &zc);
      ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 1, &s1, &c1, &t_metal[r], &um, &metal_zc);
      ltap_metal_benchmark_filter_agg_persistent(price, disc, qty, n, 24.0f, 0.05f, 0.07f, &s2, &c2, &t_persist[r], &pzc);
    }
    std::sort(t_simd.begin(), t_simd.end());
    std::sort(t_metal.begin(), t_metal.end());
    std::sort(t_persist.begin(), t_persist.end());

    double bytes_gb = (static_cast<double>(n) * 3.0 * sizeof(float)) / 1e9;
    double simd_gbps = bytes_gb / (t_simd[3] / 1e3);
    double metal_gbps = bytes_gb / (t_metal[3] / 1e3);
    double persist_gbps = bytes_gb / (t_persist[3] / 1e3);
    printf("FP32 N=%9zu | NEON=%6.2fms (%5.1f GB/s) | Metal-PerCall=%6.2fms (%5.1f GB/s) | Metal-Persist=%6.2fms (%5.1f GB/s) | Speedup=%.2fx\n",
           n, t_simd[3], simd_gbps, t_metal[3], metal_gbps, t_persist[3], persist_gbps,
           t_simd[3] / t_persist[3]);

    jf << "    {\"n\": " << n << ", \"bytes_mb\": " << (bytes_gb * 1000.0)
       << ", \"neon_ms\": " << t_simd[3] << ", \"neon_gbps\": " << simd_gbps
       << ", \"metal_ms\": " << t_metal[3] << ", \"metal_gbps\": " << metal_gbps
       << ", \"metal_persistent_ms\": " << t_persist[3]
       << ", \"metal_persistent_gbps\": " << persist_gbps
       << ", \"persistent_vs_neon_speedup\": " << (t_simd[3] / t_persist[3])
       << ", \"persistent_vs_percall_speedup\": " << (t_metal[3] / t_persist[3])
       << ", \"zero_copy\": " << pzc << "}" << (idx + 1 < sizes.size() ? "," : "") << "\n";

    ltap_metal_evict_buffer(price);
    ltap_metal_evict_buffer(disc);
    ltap_metal_evict_buffer(qty);
    pool.deallocate_aligned(price, n * sizeof(float), kPageAlign);
    pool.deallocate_aligned(disc, n * sizeof(float), kPageAlign);
    pool.deallocate_aligned(qty, n * sizeof(float), kPageAlign);
  }
  jf << "  ],\n";

  // 2. Fixed-Point INT64 Decimal Filter-Agg (Exact 64-bit integer arithmetic)
  jf << "  \"metal_int64_decimal\": [\n";
  std::vector<size_t> kernel_sizes = {2'000'000, 8'000'000, 16'000'000, 32'000'000};
  for (size_t idx = 0; idx < kernel_sizes.size(); ++idx) {
    size_t n = kernel_sizes[idx];
    auto* price = static_cast<int64_t*>(pool.allocate_aligned(n * sizeof(int64_t), kPageAlign));
    auto* disc = static_cast<int64_t*>(pool.allocate_aligned(n * sizeof(int64_t), kPageAlign));
    auto* qty = static_cast<int64_t*>(pool.allocate_aligned(n * sizeof(int64_t), kPageAlign));
    for (size_t i = 0; i < n; ++i) {
      price[i] = 1000 + static_cast<int64_t>(i % 10000);
      disc[i] = static_cast<int64_t>(i % 10);
      qty[i] = static_cast<int64_t>(i % 50);
    }

    int64_t sc = 0, sm = 0;
    uint64_t cc = 0, cm = 0;
    double tmp = 0;
    int zc = 0;
    ltap_metal_benchmark_int64_decimal(price, disc, qty, n, 24, 5, 7, 0, &sc, &cc, &tmp, &zc);
    ltap_metal_benchmark_int64_decimal(price, disc, qty, n, 24, 5, 7, 1, &sm, &cm, &tmp, &zc);
    if (sc != sm || cc != cm) {
      fprintf(stderr, "INT64 decimal MISMATCH: cpu=(%lld,%llu) metal=(%lld,%llu)\n",
              (long long)sc, (unsigned long long)cc, (long long)sm, (unsigned long long)cm);
      return 1;
    }

    std::vector<double> t_cpu(7), t_gpu(7);
    for (int r = 0; r < 7; ++r) {
      ltap_metal_benchmark_int64_decimal(price, disc, qty, n, 24, 5, 7, 0, &sc, &cc, &t_cpu[r], &zc);
      ltap_metal_benchmark_int64_decimal(price, disc, qty, n, 24, 5, 7, 1, &sm, &cm, &t_gpu[r], &zc);
    }
    std::sort(t_cpu.begin(), t_cpu.end());
    std::sort(t_gpu.begin(), t_gpu.end());
    double bytes_gb = (static_cast<double>(n) * 3.0 * sizeof(int64_t)) / 1e9;
    double cpu_gbps = bytes_gb / (t_cpu[3] / 1e3);
    double gpu_gbps = bytes_gb / (t_gpu[3] / 1e3);
    printf("INT64 N=%9zu | CPU=%6.2fms (%5.1f GB/s) | Metal-Persist=%6.2fms (%5.1f GB/s) | Speedup=%.2fx | Exact=OK\n",
           n, t_cpu[3], cpu_gbps, t_gpu[3], gpu_gbps, t_cpu[3] / t_gpu[3]);

    jf << "    {\"n\": " << n << ", \"bytes_mb\": " << (bytes_gb * 1000.0)
       << ", \"cpu_ms\": " << t_cpu[3] << ", \"cpu_gbps\": " << cpu_gbps
       << ", \"metal_ms\": " << t_gpu[3] << ", \"metal_gbps\": " << gpu_gbps
       << ", \"speedup\": " << (t_cpu[3] / t_gpu[3])
       << ", \"exact_match\": true, \"zero_copy\": " << zc << "}"
       << (idx + 1 < kernel_sizes.size() ? "," : "") << "\n";

    ltap_metal_evict_buffer(price);
    ltap_metal_evict_buffer(disc);
    ltap_metal_evict_buffer(qty);
    pool.deallocate_aligned(price, n * sizeof(int64_t), kPageAlign);
    pool.deallocate_aligned(disc, n * sizeof(int64_t), kPageAlign);
    pool.deallocate_aligned(qty, n * sizeof(int64_t), kPageAlign);
  }
  jf << "  ],\n";

  // 3. Radix Hash GROUP BY (64 buckets, exact int64 sums + counts)
  jf << "  \"metal_radix_groupby\": [\n";
  const uint32_t kBuckets = 64;
  for (size_t idx = 0; idx < kernel_sizes.size(); ++idx) {
    size_t n = kernel_sizes[idx];
    auto* keys = static_cast<uint32_t*>(pool.allocate_aligned(n * sizeof(uint32_t), kPageAlign));
    auto* vals = static_cast<int64_t*>(pool.allocate_aligned(n * sizeof(int64_t), kPageAlign));
    for (size_t i = 0; i < n; ++i) {
      keys[i] = static_cast<uint32_t>((i * 2654435761u) >> 26);
      vals[i] = 100 + static_cast<int64_t>(i % 1000);
    }

    std::vector<int64_t> cpu_sums(kBuckets), gpu_sums(kBuckets);
    std::vector<uint64_t> cpu_cnts(kBuckets), gpu_cnts(kBuckets);
    double tmp = 0;
    int zc = 0;
    ltap_metal_benchmark_radix_groupby(keys, vals, n, kBuckets, 0, cpu_sums.data(), cpu_cnts.data(), &tmp, &zc);
    ltap_metal_benchmark_radix_groupby(keys, vals, n, kBuckets, 1, gpu_sums.data(), gpu_cnts.data(), &tmp, &zc);
    for (uint32_t b = 0; b < kBuckets; ++b) {
      if (cpu_sums[b] != gpu_sums[b] || cpu_cnts[b] != gpu_cnts[b]) {
        fprintf(stderr, "Radix GROUP BY MISMATCH at bucket %u: cpu=(%lld,%llu) gpu=(%lld,%llu)\n",
                b, (long long)cpu_sums[b], (unsigned long long)cpu_cnts[b],
                (long long)gpu_sums[b], (unsigned long long)gpu_cnts[b]);
        return 1;
      }
    }

    std::vector<double> t_cpu(7), t_gpu(7);
    for (int r = 0; r < 7; ++r) {
      ltap_metal_benchmark_radix_groupby(keys, vals, n, kBuckets, 0, cpu_sums.data(), cpu_cnts.data(), &t_cpu[r], &zc);
      ltap_metal_benchmark_radix_groupby(keys, vals, n, kBuckets, 1, gpu_sums.data(), gpu_cnts.data(), &t_gpu[r], &zc);
    }
    std::sort(t_cpu.begin(), t_cpu.end());
    std::sort(t_gpu.begin(), t_gpu.end());
    double bytes_gb = (static_cast<double>(n) * (sizeof(uint32_t) + sizeof(int64_t))) / 1e9;
    double cpu_gbps = bytes_gb / (t_cpu[3] / 1e3);
    double gpu_gbps = bytes_gb / (t_gpu[3] / 1e3);
    printf("RADIX N=%9zu | CPU=%6.2fms (%5.1f GB/s) | Metal-Persist=%6.2fms (%5.1f GB/s) | Speedup=%.2fx | 64/64=OK\n",
           n, t_cpu[3], cpu_gbps, t_gpu[3], gpu_gbps, t_cpu[3] / t_gpu[3]);

    jf << "    {\"n\": " << n << ", \"buckets\": " << kBuckets
       << ", \"bytes_mb\": " << (bytes_gb * 1000.0)
       << ", \"cpu_ms\": " << t_cpu[3] << ", \"cpu_gbps\": " << cpu_gbps
       << ", \"metal_ms\": " << t_gpu[3] << ", \"metal_gbps\": " << gpu_gbps
       << ", \"speedup\": " << (t_cpu[3] / t_gpu[3])
       << ", \"exact_match\": true, \"zero_copy\": " << zc << "}"
       << (idx + 1 < kernel_sizes.size() ? "," : "") << "\n";

    ltap_metal_evict_buffer(keys);
    ltap_metal_evict_buffer(vals);
    pool.deallocate_aligned(keys, n * sizeof(uint32_t), kPageAlign);
    pool.deallocate_aligned(vals, n * sizeof(int64_t), kPageAlign);
  }
  jf << "  ],\n";

  // 4. Multi-threaded Allocator Benchmark: System malloc/free vs Two-Tier BumpArena (1..8 threads)
  jf << "  \"allocator_bench\": [\n";
  std::vector<int> thread_counts = {1, 2, 4, 8};
  for (size_t ti = 0; ti < thread_counts.size(); ++ti) {
    int nt = thread_counts[ti];
    const int iters = 200'000;

    auto t0 = std::chrono::steady_clock::now();
    {
      std::vector<std::thread> ts;
      for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&]() {
          std::vector<void*> ptrs;
          ptrs.reserve(1024);
          for (int i = 0; i < iters; ++i) {
            ptrs.push_back(std::malloc(64 + (i % 192)));
            if (ptrs.size() == 1024) {
              for (void* p : ptrs) std::free(p);
              ptrs.clear();
            }
          }
          for (void* p : ptrs) std::free(p);
        });
      }
      for (auto& th : ts) th.join();
    }
    double malloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto t1 = std::chrono::steady_clock::now();
    {
      std::vector<std::thread> ts;
      for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&]() {
          BumpArena arena(pool, 2 * 1024 * 1024);
          for (int i = 0; i < iters; ++i) {
            (void)arena.allocate(64 + (i % 192), 64);
            if ((i & 1023) == 1023) arena.reset();
          }
        });
      }
      for (auto& th : ts) th.join();
    }
    double arena_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    printf("Alloc Threads=%d | system malloc=%6.2fms | BumpArena O(1)=%6.2fms | speedup=%.2fx\n",
           nt, malloc_ms, arena_ms, malloc_ms / arena_ms);
    jf << "    {\"threads\": " << nt << ", \"malloc_ms\": " << malloc_ms
       << ", \"bump_arena_ms\": " << arena_ms << ", \"speedup\": " << (malloc_ms / arena_ms) << "}"
       << (ti + 1 < thread_counts.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";
  jf.close();
  return 0;
}
