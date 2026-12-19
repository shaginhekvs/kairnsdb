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

extern "C" int ltap_metal_benchmark_filter_agg(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi, int force_mode,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_used_metal,
    int* out_zero_copy);

using namespace ltap;

int main(int argc, char** argv) {
  std::string out_json = (argc > 1) ? argv[1] : "/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/hardware_results.json";

  // 1. Metal UMA Zero-Copy vs ARM NEON SIMD Crossover Sweep (100K -> 32M rows)
  MemoryPool pool(2ULL * 1024 * 1024 * 1024);
  std::vector<size_t> sizes = {100'000, 500'000, 1'000'000, 2'000'000, 4'000'000, 8'000'000, 16'000'000, 32'000'000};
  std::ofstream jf(out_json);
  jf << "{\n  \"metal_vs_simd_sweep\": [\n";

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

    // Warmup both
    double s0 = 0, s1 = 0, ms_tmp = 0;
    uint64_t c0 = 0, c1 = 0;
    int um = 0, zc = 0;
    ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 0, &s0, &c0, &ms_tmp, &um, &zc);
    ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 1, &s1, &c1, &ms_tmp, &um, &zc);

    // Median of 5 runs
    std::vector<double> t_simd(5), t_metal(5), t_auto(5);
    int auto_used_metal = 0, metal_zc = 0;
    for (int r = 0; r < 5; ++r) {
      ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 0, &s0, &c0, &t_simd[r], &um, &zc);
      ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 1, &s1, &c1, &t_metal[r], &um, &metal_zc);
      ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, -1, &s1, &c1, &t_auto[r], &auto_used_metal, &zc);
    }
    std::sort(t_simd.begin(), t_simd.end());
    std::sort(t_metal.begin(), t_metal.end());
    std::sort(t_auto.begin(), t_auto.end());

    double bytes_gb = (static_cast<double>(n) * 3.0 * sizeof(float)) / 1e9;
    double simd_gbps = bytes_gb / (t_simd[2] / 1e3);
    double metal_gbps = bytes_gb / (t_metal[2] / 1e3);
    printf("N=%9zu | NEON=%6.2fms (%5.1f GB/s) | Metal-ZC=%6.2fms (%5.1f GB/s) | Auto=%6.2fms (metal=%d, zc=%d)\n",
           n, t_simd[2], simd_gbps, t_metal[2], metal_gbps, t_auto[2], auto_used_metal, metal_zc);

    jf << "    {\"n\": " << n << ", \"bytes_mb\": " << (bytes_gb * 1000.0)
       << ", \"neon_ms\": " << t_simd[2] << ", \"neon_gbps\": " << simd_gbps
       << ", \"metal_ms\": " << t_metal[2] << ", \"metal_gbps\": " << metal_gbps
       << ", \"auto_ms\": " << t_auto[2] << ", \"auto_used_metal\": " << auto_used_metal
       << ", \"zero_copy\": " << metal_zc << "}" << (idx + 1 < sizes.size() ? "," : "") << "\n";

    pool.deallocate_aligned(price, n * sizeof(float), kPageAlign);
    pool.deallocate_aligned(disc, n * sizeof(float), kPageAlign);
    pool.deallocate_aligned(qty, n * sizeof(float), kPageAlign);
  }
  jf << "  ],\n";

  // 2. Multi-threaded Allocator Benchmark: System malloc/free vs Two-Tier BumpArena (4 & 8 threads)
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
            if ((i & 1023) == 1023) arena.reset();  // O(1) bulk query teardown!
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
