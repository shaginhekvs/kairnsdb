#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace ltap {

// Apple Silicon uses 16 KB VM pages; aligning Arrow/columnar buffers to 16 KB
// enables true zero-copy MTLBuffer (newBufferWithBytesNoCopy, StorageModeShared)
// and also satisfies x86_64 4 KB page & 64-byte AVX-512 cache-line alignment.
inline constexpr size_t kPageAlign = 16384;
inline constexpr size_t kDefaultSlabBytes = 2 * 1024 * 1024;  // 2 MB slabs

// Isolated memory budget pool for Plane 1 + Native Execution (never touches SQLite's heap).
class MemoryPool {
 public:
  explicit MemoryPool(size_t hard_limit_bytes = 4ULL * 1024 * 1024 * 1024)
      : hard_limit_(hard_limit_bytes),
        spill_threshold_(static_cast<size_t>(hard_limit_bytes * 0.85)) {}

  // Allocates page-aligned memory (16 KB aligned by default) under hard cap.
  void* allocate_aligned(size_t bytes, size_t alignment = kPageAlign) {
    if (bytes == 0) return nullptr;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    if (bytes > SIZE_MAX - (alignment - 1)) {
      oom_rejections_.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    // Round size up to multiple of alignment so Metal newBufferWithBytesNoCopy succeeds.
    size_t padded = (bytes + alignment - 1) & ~(alignment - 1);

    size_t cur = used_.load(std::memory_order_relaxed);
    while (true) {
      if (padded > hard_limit_ - cur) {
        oom_rejections_.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (used_.compare_exchange_weak(cur, cur + padded,
                                      std::memory_order_acq_rel,
                                      std::memory_order_relaxed)) {
        break;
      }
    }

    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, padded) != 0 || !ptr) {
      used_.fetch_sub(padded, std::memory_order_release);
      return nullptr;
    }

    size_t peak = peak_.load(std::memory_order_relaxed);
    size_t now = cur + padded;
    while (now > peak &&
           !peak_.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    alloc_count_.fetch_add(1, std::memory_order_relaxed);
    return ptr;
  }

  void deallocate_aligned(void* ptr, size_t bytes, size_t alignment = kPageAlign) {
    if (!ptr || bytes == 0) return;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    size_t padded = (bytes + alignment - 1) & ~(alignment - 1);
    std::free(ptr);
    used_.fetch_sub(padded, std::memory_order_release);
  }

  size_t used_bytes() const { return used_.load(std::memory_order_acquire); }
  size_t peak_bytes() const { return peak_.load(std::memory_order_acquire); }
  size_t hard_limit_bytes() const { return hard_limit_; }
  bool should_spill() const { return used_bytes() >= spill_threshold_; }
  uint64_t oom_rejections() const { return oom_rejections_.load(std::memory_order_relaxed); }
  uint64_t alloc_count() const { return alloc_count_.load(std::memory_order_relaxed); }

 private:
  size_t hard_limit_;
  size_t spill_threshold_;
  std::atomic<size_t> used_{0};
  std::atomic<size_t> peak_{0};
  std::atomic<uint64_t> oom_rejections_{0};
  std::atomic<uint64_t> alloc_count_{0};
};

// Charge container nodes and capacity at their native alignment. Copies
// share the budget, even when a snapshot outlives the store that created it.
template <class T>
struct PoolAllocator {
  using value_type = T;
  std::shared_ptr<MemoryPool> pool;

  explicit PoolAllocator(std::shared_ptr<MemoryPool> p = {}) : pool(std::move(p)) {}
  template <class U>
  PoolAllocator(const PoolAllocator<U>& a) : pool(a.pool) {}

  T* allocate(size_t n) {
    if (!pool || n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    auto* p = pool->allocate_aligned(n * sizeof(T), alignof(T));
    if (!p) throw std::bad_alloc();
    return static_cast<T*>(p);
  }
  void deallocate(T* p, size_t n) noexcept {
    pool->deallocate_aligned(p, n * sizeof(T), alignof(T));
  }
  template <class U>
  bool operator==(const PoolAllocator<U>& a) const noexcept { return pool == a.pool; }
};

// Tier 1: Per-thread 2 MB slab / pointer-bump arena with O(1) bulk reset.
// Zero per-object free(), zero malloc lock contention, zero fragmentation.
class BumpArena {
 public:
  explicit BumpArena(MemoryPool& pool, size_t slab_bytes = kDefaultSlabBytes)
      : pool_(pool), slab_bytes_(slab_bytes) {}

  ~BumpArena() { release_all(); }

  BumpArena(const BumpArena&) = delete;
  BumpArena& operator=(const BumpArena&) = delete;

  void* allocate(size_t bytes, size_t alignment = 64) {
    if (bytes == 0) return nullptr;
    if (alignment < 8) alignment = 8;

    if (cur_slab_idx_ < slabs_.size()) {
      Slab& s = slabs_[cur_slab_idx_];
      size_t aligned_off = (s.offset + alignment - 1) & ~(alignment - 1);
      if (aligned_off + bytes <= s.capacity) {
        s.offset = aligned_off + bytes;
        return static_cast<uint8_t*>(s.ptr) + aligned_off;
      }
      // Try next pre-allocated slab if available (from prior reset)
      if (cur_slab_idx_ + 1 < slabs_.size()) {
        ++cur_slab_idx_;
        Slab& next = slabs_[cur_slab_idx_];
        if (bytes <= next.capacity) {
          next.offset = bytes;
          return next.ptr;
        }
      }
    }

    size_t alloc_size = bytes > slab_bytes_ ? bytes : slab_bytes_;
    size_t slab_align = alignment > kPageAlign ? alignment : kPageAlign;
    void* mem = pool_.allocate_aligned(alloc_size, slab_align);
    if (!mem) return nullptr;
    size_t padded = (alloc_size + slab_align - 1) & ~(slab_align - 1);
    slabs_.push_back(Slab{mem, padded, bytes, slab_align});
    cur_slab_idx_ = slabs_.size() - 1;
    return mem;
  }

  // O(1) logical reset: keeps allocated slabs warm for next query/batch.
  void reset() {
    for (auto& s : slabs_) s.offset = 0;
    cur_slab_idx_ = 0;
  }

  // Returns all slabs back to the MemoryPool.
  void release_all() {
    for (auto& s : slabs_) {
      pool_.deallocate_aligned(s.ptr, s.capacity, s.alignment);
    }
    slabs_.clear();
    cur_slab_idx_ = 0;
  }

  size_t total_allocated() const {
    size_t sum = 0;
    for (const auto& s : slabs_) sum += s.offset;
    return sum;
  }

  size_t slab_count() const { return slabs_.size(); }

 private:
  struct Slab {
    void* ptr;
    size_t capacity;
    size_t offset;
    size_t alignment;
  };
  MemoryPool& pool_;
  size_t slab_bytes_;
  std::vector<Slab> slabs_;
  size_t cur_slab_idx_{0};
};

// Tier 2: explicit epoch guards for retired objects. Reader exit drains pending work.
class EpochManager {
 public:
  static constexpr size_t kMaxThreads = 64;
  static constexpr uint64_t kInactive = UINT64_MAX;

  EpochManager() {
    for (auto& slot : reader_epochs_) {
      slot.epoch.store(kInactive, std::memory_order_relaxed);
      slot.in_use.store(false, std::memory_order_relaxed);
    }
  }

  ~EpochManager() {
    // Reclaim all remaining retired objects on shutdown.
    std::lock_guard<std::mutex> lk(retire_mu_);
    for (auto& item : retired_) {
      item.deleter();
    }
    retired_.clear();
  }

  // RAII reader guard: pins current global epoch in a dedicated slot.
  class ReadGuard {
   public:
    explicit ReadGuard(EpochManager& mgr) : mgr_(mgr) {
      slot_ = mgr_.acquire_slot();
      uint64_t e = mgr_.global_epoch_.load(std::memory_order_acquire);
      mgr_.reader_epochs_[slot_].epoch.store(e, std::memory_order_release);
      // Fence ensures subsequent snapshot pointer load observes >= epoch e
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    ~ReadGuard() {
      mgr_.reader_epochs_[slot_].epoch.store(kInactive, std::memory_order_release);
      mgr_.reader_epochs_[slot_].in_use.store(false, std::memory_order_release);
      mgr_.try_reclaim();
    }
    ReadGuard(const ReadGuard&) = delete;
    ReadGuard& operator=(const ReadGuard&) = delete;

   private:
    EpochManager& mgr_;
    size_t slot_;
  };

  uint64_t advance_epoch() {
    return global_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
  }

  // Schedules deleter to run once all active readers have moved past current epoch.
  void retire(std::function<void()> deleter) {
    uint64_t retire_epoch = global_epoch_.load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lk(retire_mu_);
    retired_.push_back(RetiredItem{retire_epoch, std::move(deleter)});
  }

  // Reclaims all retired objects strictly older than the minimum active reader epoch.
  size_t try_reclaim() {
    std::list<RetiredItem> to_delete;
    {
      // Serialize the scan with retire(). A scan taken before a new retirement
      // cannot prove that a reader of the newly retired object has left.
      std::lock_guard<std::mutex> lk(retire_mu_);
      if (retired_.empty()) return 0;
      uint64_t min_active = kInactive;
      for (const auto& slot : reader_epochs_) {
        uint64_t e = slot.epoch.load(std::memory_order_acquire);
        if (e < min_active) min_active = e;
      }
      for (auto it = retired_.begin(); it != retired_.end();) {
        auto item = it++;
        if (item->epoch < min_active)
          to_delete.splice(to_delete.end(), retired_, item);
      }
    }
    for (auto& item : to_delete) item.deleter();
    reclaimed_total_.fetch_add(to_delete.size(), std::memory_order_relaxed);
    return to_delete.size();
  }

  uint64_t current_epoch() const { return global_epoch_.load(std::memory_order_acquire); }
  uint64_t reclaimed_total() const { return reclaimed_total_.load(std::memory_order_relaxed); }

 private:
  struct alignas(64) ReaderSlot {
    std::atomic<uint64_t> epoch{kInactive};
    std::atomic<bool> in_use{false};
  };

  size_t acquire_slot() {
    while (true) {
      for (size_t i = 0; i < kMaxThreads; ++i) {
        bool expected = false;
        if (reader_epochs_[i].in_use.compare_exchange_weak(
                expected, true, std::memory_order_acquire,
                std::memory_order_relaxed)) {
          return i;
        }
      }
    }
  }

  struct RetiredItem {
    uint64_t epoch;
    std::function<void()> deleter;
  };

  alignas(64) std::atomic<uint64_t> global_epoch_{1};
  ReaderSlot reader_epochs_[kMaxThreads];
  std::mutex retire_mu_;
  std::list<RetiredItem> retired_;
  std::atomic<uint64_t> reclaimed_total_{0};
};

}  // namespace ltap
