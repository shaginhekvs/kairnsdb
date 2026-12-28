#pragma once
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arrow_c_data.h"
#include "ltap_allocator.hpp"
#include "sqlite_olap_plugin.h"

namespace ltap {

enum class ValueType : uint8_t {
  kNull = 0,
  kInt64 = 1,
  kDouble = 2,
  kText = 3,
  kBlob = 4,
};

struct RowValue {
  ValueType type = ValueType::kNull;
  int64_t i64 = 0;
  double f64 = 0.0;
  std::string str;

  static RowValue make_null() { return RowValue{}; }
  static RowValue make_int(int64_t v) {
    RowValue r;
    r.type = ValueType::kInt64;
    r.i64 = v;
    return r;
  }
  static RowValue make_double(double v) {
    // SQLite converts IEEE NaN to NULL; preserve exact SQLite semantics at boundary!
    if (std::isnan(v)) return make_null();
    RowValue r;
    r.type = ValueType::kDouble;
    r.f64 = (v == 0.0) ? 0.0 : v;  // normalize -0.0
    return r;
  }
  static RowValue make_text(std::string s) {
    RowValue r;
    r.type = ValueType::kText;
    r.str = std::move(s);
    return r;
  }
  static RowValue make_blob(std::string s) {
    RowValue r;
    r.type = ValueType::kBlob;
    r.str = std::move(s);
    return r;
  }

  uint8_t storage_class_bit() const {
    switch (type) {
      case ValueType::kNull:   return LTAP_TYPE_NULL;
      case ValueType::kInt64:  return LTAP_TYPE_INT;
      case ValueType::kDouble: return LTAP_TYPE_REAL;
      case ValueType::kText:   return LTAP_TYPE_TEXT;
      case ValueType::kBlob:   return LTAP_TYPE_BLOB;
    }
    return LTAP_TYPE_NULL;
  }
};

enum class DeltaOp : uint8_t { kInsert = 1, kUpdate = 2, kDelete = 3 };

struct RowDelta {
  std::string table_name;
  int64_t old_rowid = 0;
  int64_t new_rowid = 0;
  DeltaOp op = DeltaOp::kInsert;
  std::vector<RowValue> new_values;
  uint64_t stmt_seq = 0;
};

struct CommittedBatch {
  uint64_t lsn = 0;
  uint64_t wal_mx_frame = 0;
  uint32_t wal_salt1 = 0;
  uint32_t wal_salt2 = 0;
  std::vector<RowDelta> deltas;
};

struct ColumnSchema {
  std::string name;
  ValueType declared_type = ValueType::kNull;
  bool is_strict = false;
  std::string collation = "BINARY";
};

struct TableSchema {
  std::string name;
  bool without_rowid = false;
  bool is_strict = false;
  bool has_custom_collation = false;
  std::vector<ColumnSchema> columns;
  bool has_generated_columns = false;
};

// 16 KB page-aligned columnar batch backed by Plane 1 MemoryPool.
// Safe for zero-copy Arrow C Data Interface export and zero-copy Metal UMA MTLBuffer wrapping.
struct AlignedColumnBuffer {
  ValueType physical_type = ValueType::kNull;
  uint8_t type_mask = 0;  // 5-bit SQLite storage-class homogeneity mask
  int64_t min_i64 = INT64_MAX;
  int64_t max_i64 = INT64_MIN;
  double min_f64 = 1e308;
  double max_f64 = -1e308;

  std::shared_ptr<MemoryPool> pool;
  uint8_t* validity = nullptr;
  size_t validity_bytes = 0;
  void* data = nullptr;
  size_t data_bytes = 0;
  int32_t* offsets = nullptr;
  size_t offsets_bytes = 0;
  size_t row_count = 0;
  size_t null_count = 0;

  // Optional Frame-of-Reference BitPacked L1 representation for integer columns
  bool is_bitpacked = false;
  int64_t for_base = 0;
  uint8_t bit_width = 64;
  uint8_t* packed_data = nullptr;
  size_t packed_bytes = 0;

  ~AlignedColumnBuffer() {
    if (pool) {
      if (validity) pool->deallocate_aligned(validity, validity_bytes, kPageAlign);
      if (data) pool->deallocate_aligned(data, data_bytes, kPageAlign);
      if (offsets) pool->deallocate_aligned(offsets, offsets_bytes, kPageAlign);
      if (packed_data) pool->deallocate_aligned(packed_data, packed_bytes, kPageAlign);
    }
  }
  AlignedColumnBuffer() = default;
  AlignedColumnBuffer(const AlignedColumnBuffer&) = delete;
  AlignedColumnBuffer& operator=(const AlignedColumnBuffer&) = delete;
};

struct ColumnarSegment {
  uint64_t segment_id = 0;
  uint64_t min_lsn = 0;
  uint64_t max_lsn = 0;
  bool is_l1_compressed = false;
  size_t num_rows = 0;
  std::vector<int64_t> rowids;
  std::vector<std::shared_ptr<AlignedColumnBuffer>> columns;
};

// A segment ordinal belongs to a TableSnapshot. Published lists are immutable.
// A new snapshot shares all untouched lists with its predecessor.
class DeleteVector {
 public:
  using Positions = std::vector<size_t, PoolAllocator<size_t>>;
  using Entry = std::pair<const size_t, std::shared_ptr<const Positions>>;
  explicit DeleteVector(const std::shared_ptr<MemoryPool>& pool)
      : lists_(PoolAllocator<Entry>(pool)) {}

  const Positions& positions(size_t segment) const {
    static const Positions empty;
    auto it = lists_.find(segment);
    return it == lists_.end() ? empty : *it->second;
  }

  // Number of hidden physical rows, including older versions of reused keys.
  size_t count() const { return count_; }
  bool empty() const { return count_ == 0; }

 private:
  friend class LtapStore;
  void add_positions(size_t segment, std::vector<size_t>& added);
  std::unordered_map<size_t, std::shared_ptr<const Positions>, std::hash<size_t>,
                     std::equal_to<size_t>, PoolAllocator<Entry>> lists_;
  size_t count_ = 0;
};

struct TableSnapshot {
  TableSchema schema;
  uint64_t schema_epoch = 1;
  std::vector<std::shared_ptr<const ColumnarSegment>> segments;  // L1 base + L0 deltas
  std::shared_ptr<const DeleteVector> deleted_rowids;
  // Per-column bitwise-OR of 5-bit storage-class masks across all segments
  std::vector<uint8_t> combined_type_masks;
  std::vector<int64_t> global_min_i64;
  std::vector<int64_t> global_max_i64;
  size_t total_live_rows = 0;

  bool arrow_layout_compatible() const;

  // Checks 3-tier SQLite dynamic typing soundness for column `col_idx`.
  // Returns resolved static Arrow ValueType, or kNull if mixed/unsafe (must fail-closed to SQLite).
  ValueType resolve_static_type(size_t col_idx, bool* safe_for_olap) const;
};

struct Manifest {
  uint64_t snapshot_lsn = 0;
  uint64_t wal_mx_frame = 0;
  uint32_t wal_salt1 = 0;
  uint32_t wal_salt2 = 0;
  uint64_t schema_epoch = 1;
  std::unordered_map<std::string, std::shared_ptr<const TableSnapshot>> tables;
};

// Plane 1 LTAP Store: immutable snapshot reads, background Log Applier & Compactor,
// 16 KB page-aligned zero-copy Arrow export, and OLTP p99 backpressure tracking.
class LtapStore {
 public:
  explicit LtapStore(size_t memory_limit_bytes = 4ULL * 1024 * 1024 * 1024);
  ~LtapStore();

  void register_table(const TableSchema& schema);
  void ingest_initial_rows(const std::string& table_name,
                           const std::vector<int64_t>& rowids,
                           const std::vector<std::vector<RowValue>>& rows,
                           uint64_t lsn = 1);

  // Enqueues committed post-WAL-append batch into the async Applier queue.
  uint64_t enqueue_committed_batch(CommittedBatch batch);

  // Blocks until background Applier has materialized >= target_lsn (for PRAGMA ltap_sync='strict').
  bool wait_for_lsn(uint64_t target_lsn, uint32_t timeout_ms = 5000);

  // Forces L0 -> L1 BitPacked compaction for a table (or all tables if empty).
  void compact_now(const std::string& table_name = "");

  // Called on VACUUM or DDL: bumps schema_epoch and invalidates stale segments.
  void invalidate_all_tables();

  // The returned reference pins exactly this manifest after the lock is released.
  std::shared_ptr<const Manifest> current_manifest() const;

  // Exports a consistent zero-copy ArrowArrayStream for `table_name` at `snapshot_lsn`.
  int export_table_arrow_stream(const std::string& table_name,
                                uint64_t snapshot_lsn,
                                ArrowArrayStream* out_stream) const;

  // ctx must be a Manifest pinned by the caller for the lifetime of the token.
  static int c_open_snapshot_stream(void* ctx, const char* table_name,
                                    uint64_t snapshot_lsn, ArrowArrayStream* out_stream);

  // Static C callback suitable for SnapshotToken::open_table_stream
  static int c_open_table_stream(void* ctx, const char* table_name,
                                 uint64_t snapshot_lsn,
                                 ArrowArrayStream* out_stream);

  // OLTP backpressure telemetry: records recent OLTP txn latency in microseconds.
  void record_oltp_latency_us(uint64_t us);
  bool is_oltp_under_pressure() const;

  MemoryPool& memory_pool() { return *pool_; }
  EpochManager& epoch_manager() { return epoch_mgr_; }
  uint64_t applied_lsn() const { return applied_lsn_.load(std::memory_order_acquire); }
  uint64_t durable_lsn() const { return durable_lsn_.load(std::memory_order_acquire); }
  void mark_durable_lsn(uint64_t lsn) { durable_lsn_.store(lsn, std::memory_order_release); }

 private:
  void publish_locked(std::shared_ptr<const Manifest> next);
  void invalidate_locked(uint64_t lsn);
  void mark_applied(uint64_t lsn);
  void applier_loop();
  void apply_batch_locked(const CommittedBatch& batch);
  std::shared_ptr<ColumnarSegment> build_segment(const TableSchema& schema,
                                                 const std::vector<int64_t>& rowids,
                                                 const std::vector<std::vector<RowValue>>& rows,
                                                 uint64_t lsn,
                                                 bool bitpack_l1);

  std::shared_ptr<MemoryPool> pool_;
  EpochManager epoch_mgr_;

  mutable std::mutex manifest_mu_;
  std::shared_ptr<const Manifest> manifest_;
  // Writer-only, protected by manifest_mu_. Readers never consult this index.
  struct Location { size_t segment, row; };
  using IndexAllocator = PoolAllocator<std::pair<const int64_t, Location>>;
  using RowIndex = std::unordered_map<int64_t, Location, std::hash<int64_t>,
                                      std::equal_to<int64_t>, IndexAllocator>;
  std::unordered_map<std::string, RowIndex> live_rows_;

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::vector<CommittedBatch> pending_queue_;
  bool stop_ = false;
  std::thread applier_thread_;

  std::atomic<uint64_t> next_lsn_{1};
  std::atomic<uint64_t> applied_lsn_{0};
  std::atomic<uint64_t> durable_lsn_{0};
  std::atomic<uint64_t> next_segment_id_{1};

  std::mutex lsn_mu_;
  std::condition_variable lsn_cv_;

  // Sliding-window OLTP latency backpressure gauge
  std::atomic<uint64_t> oltp_ema_us_{10};
  std::atomic<uint64_t> oltp_baseline_us_{10};
};

// SIMD-accelerated Frame-of-Reference BitPacking helpers (ARM NEON / x86 AVX2 / scalar)
size_t bitpack_encode_i64(const int64_t* src, size_t n, int64_t& out_base,
                          uint8_t& out_bit_width, uint8_t* dst);
void bitpack_decode_i64(const uint8_t* src, size_t n, int64_t base,
                        uint8_t bit_width, int64_t* dst);

}  // namespace ltap
