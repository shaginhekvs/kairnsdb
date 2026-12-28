#include "ltap_storage.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <map>
#include <numeric>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace ltap {

// ---------------------------------------------------------------------------
// BitPacking / Frame-of-Reference (FOR) integer compression
// ---------------------------------------------------------------------------
size_t bitpack_encode_i64(const int64_t* src, size_t n, int64_t& out_base,
                          uint8_t& out_bit_width, uint8_t* dst) {
  if (n == 0) {
    out_base = 0;
    out_bit_width = 0;
    return 0;
  }
  int64_t mn = src[0], mx = src[0];
  for (size_t i = 1; i < n; ++i) {
    if (src[i] < mn) mn = src[i];
    if (src[i] > mx) mx = src[i];
  }
  out_base = mn;
  uint64_t range = static_cast<uint64_t>(mx) - static_cast<uint64_t>(mn);
  uint8_t bw = 0;
  while (range > 0) {
    ++bw;
    range >>= 1;
  }
  out_bit_width = bw;
  if (bw == 0) return 0;

  size_t total_bits = n * bw;
  size_t total_bytes = (total_bits + 7) / 8;
  if (!dst) return total_bytes;

  std::memset(dst, 0, total_bytes);
  size_t bit_pos = 0;
  for (size_t i = 0; i < n; ++i) {
    uint64_t delta = static_cast<uint64_t>(src[i]) - static_cast<uint64_t>(mn);
    for (uint8_t b = 0; b < bw; ++b) {
      if ((delta >> b) & 1ULL) {
        size_t pos = bit_pos + b;
        dst[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7u));
      }
    }
    bit_pos += bw;
  }
  return total_bytes;
}

void bitpack_decode_i64(const uint8_t* src, size_t n, int64_t base,
                        uint8_t bit_width, int64_t* dst) {
  if (n == 0) return;
  if (bit_width == 0) {
    for (size_t i = 0; i < n; ++i) dst[i] = base;
    return;
  }
  size_t bit_pos = 0;
  for (size_t i = 0; i < n; ++i) {
    uint64_t delta = 0;
    for (uint8_t b = 0; b < bit_width; ++b) {
      size_t pos = bit_pos + b;
      if ((src[pos >> 3] >> (pos & 7u)) & 1u) {
        delta |= (1ULL << b);
      }
    }
    dst[i] = static_cast<int64_t>(static_cast<uint64_t>(base) + delta);
    bit_pos += bit_width;
  }
}

// ---------------------------------------------------------------------------
// 3-Tier SQLite Dynamic Typing Soundness Resolution
// ---------------------------------------------------------------------------
ValueType TableSnapshot::resolve_static_type(size_t col_idx, bool* safe_for_olap) const {
  if (col_idx >= schema.columns.size()) {
    if (safe_for_olap) *safe_for_olap = false;
    return ValueType::kNull;
  }
  const auto& col = schema.columns[col_idx];
  // Tier 1: STRICT tables enforce storage classes at write time
  if (schema.is_strict && col.declared_type != ValueType::kNull) {
    if (safe_for_olap) *safe_for_olap = true;
    return col.declared_type;
  }

  uint8_t mask = (col_idx < combined_type_masks.size()) ? combined_type_masks[col_idx] : 0;
  uint8_t non_null = mask & ~static_cast<uint8_t>(LTAP_TYPE_NULL);

  // Empty or all-NULL column: safe using declared type (default int64)
  if (non_null == 0) {
    if (safe_for_olap) *safe_for_olap = true;
    return (col.declared_type != ValueType::kNull) ? col.declared_type : ValueType::kInt64;
  }

  // Tier 2a: Homogeneous single non-NULL storage class (covers ~99% of analytical tables)
  if ((non_null & (non_null - 1)) == 0) {
    if (safe_for_olap) *safe_for_olap = true;
    if (non_null == LTAP_TYPE_INT) return ValueType::kInt64;
    if (non_null == LTAP_TYPE_REAL) return ValueType::kDouble;
    if (non_null == LTAP_TYPE_TEXT) return ValueType::kText;
    if (non_null == LTAP_TYPE_BLOB) return ValueType::kBlob;
  }

  // Tier 2b: Mixed INT + REAL is safe to promote to fp64 ONLY IF |x| < 2^53
  if (non_null == (LTAP_TYPE_INT | LTAP_TYPE_REAL)) {
    constexpr int64_t kMaxExactDoubleInt = (1LL << 53) - 1;
    if (col_idx < global_min_i64.size() && col_idx < global_max_i64.size() &&
        global_min_i64[col_idx] >= -kMaxExactDoubleInt &&
        global_max_i64[col_idx] <= kMaxExactDoubleInt) {
      if (safe_for_olap) *safe_for_olap = true;
      return ValueType::kDouble;
    }
  }

  // Tier 3: Mixed incompatible storage classes (e.g., INT + TEXT) -> Fail-Closed to SQLite!
  if (safe_for_olap) *safe_for_olap = false;
  return ValueType::kNull;
}

// ---------------------------------------------------------------------------
// ColumnarSegment & SnapshotPin Helpers
// ---------------------------------------------------------------------------
size_t ColumnarSegment::find_row_offset(int64_t rowid) const {
  if (num_rows == 0 || rowid < min_rowid || rowid > max_rowid) return SIZE_MAX;
  if (rowids_contiguous) {
    return static_cast<size_t>(static_cast<uint64_t>(rowid) - static_cast<uint64_t>(min_rowid));
  }
  if (rowids_sorted) {
    auto it = std::lower_bound(rowids.begin(), rowids.end(), rowid);
    if (it != rowids.end() && *it == rowid) {
      return static_cast<size_t>(it - rowids.begin());
    }
    return SIZE_MAX;
  }
  for (size_t i = num_rows; i-- > 0;) {
    if (rowids[i] == rowid) return i;
  }
  return SIZE_MAX;
}

SnapshotPin::SnapshotPin(std::shared_ptr<SnapshotPinRegistry> registry,
                         std::shared_ptr<const Manifest> manifest)
    : registry_(std::move(registry)), manifest_(std::move(manifest)) {}

SnapshotPin::~SnapshotPin() { release(); }

SnapshotPin::SnapshotPin(SnapshotPin&& other) noexcept
    : registry_(std::move(other.registry_)), manifest_(std::move(other.manifest_)) {}

SnapshotPin& SnapshotPin::operator=(SnapshotPin&& other) noexcept {
  if (this != &other) {
    release();
    registry_ = std::move(other.registry_);
    manifest_ = std::move(other.manifest_);
  }
  return *this;
}

void SnapshotPin::release() {
  if (registry_ && manifest_) {
    uint64_t lsn = manifest_->snapshot_lsn;
    std::lock_guard<std::mutex> lk(registry_->mu);
    auto it = registry_->active.find(lsn);
    if (it != registry_->active.end()) {
      if (it->second.refcount > 1) {
        --it->second.refcount;
      } else {
        registry_->active.erase(it);
      }
    }
  }
  registry_.reset();
  manifest_.reset();
}

// ---------------------------------------------------------------------------
// LtapStore Implementation
// ---------------------------------------------------------------------------
LtapStore::LtapStore(size_t memory_limit_bytes)
    : pool_(std::make_shared<MemoryPool>(memory_limit_bytes)),
      pin_registry_(std::make_shared<SnapshotPinRegistry>()) {
  manifest_ = std::make_shared<Manifest>();
  manifest_history_.push_back(manifest_);
  applier_thread_ = std::thread([this]() {
#if defined(__APPLE__)
    // Run background Log Applier at UTILITY QoS so Apple Silicon P-cores stay free for OLTP!
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
    applier_loop();
  });
}

LtapStore::~LtapStore() {
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    stop_ = true;
  }
  queue_cv_.notify_all();
  if (applier_thread_.joinable()) applier_thread_.join();
}

void LtapStore::publish_manifest_locked(std::shared_ptr<const Manifest> next) {
  auto old_manifest = manifest_;
  manifest_ = next;
  if (!manifest_history_.empty() &&
      manifest_history_.back()->snapshot_lsn == next->snapshot_lsn) {
    manifest_history_.back() = next;
  } else {
    manifest_history_.push_back(next);
    while (manifest_history_.size() > kMaxManifestHistory) {
      manifest_history_.pop_front();
    }
  }
  epoch_mgr_.advance_epoch();
  epoch_mgr_.retire([old_manifest]() mutable { old_manifest.reset(); });
}

void LtapStore::register_table(const TableSchema& schema) {
  std::lock_guard<std::mutex> lk(manifest_mu_);
  auto next = std::make_shared<Manifest>(*manifest_);
  if (next->snapshot_lsn > 0) {
    next->snapshot_lsn = std::max(next->snapshot_lsn + 1,
                                  next_lsn_.fetch_add(1, std::memory_order_acq_rel));
  }
  auto snap = std::make_shared<TableSnapshot>();
  snap->schema = schema;
  snap->schema_epoch = next->schema_epoch;
  snap->combined_type_masks.assign(schema.columns.size(), 0);
  snap->global_min_i64.assign(schema.columns.size(), INT64_MAX);
  snap->global_max_i64.assign(schema.columns.size(), INT64_MIN);
  next->tables[schema.name] = snap;
  publish_manifest_locked(next);
}

std::shared_ptr<ColumnarSegment> LtapStore::build_segment(
    const TableSchema& schema, const std::vector<int64_t>& rowids,
    const std::vector<std::vector<RowValue>>& rows, uint64_t lsn,
    bool bitpack_l1) {
  auto seg = std::make_shared<ColumnarSegment>();
  seg->segment_id = next_segment_id_.fetch_add(1, std::memory_order_relaxed);
  seg->min_lsn = lsn;
  seg->max_lsn = lsn;
  seg->is_l1_compressed = bitpack_l1;
  seg->num_rows = rows.size();
  seg->rowids = rowids;
  if (!rowids.empty()) {
    int64_t mn = rowids[0], mx = rowids[0];
    bool sorted = true;
    for (size_t i = 1; i < rowids.size(); ++i) {
      if (rowids[i] <= rowids[i - 1]) sorted = false;
      if (rowids[i] < mn) mn = rowids[i];
      if (rowids[i] > mx) mx = rowids[i];
    }
    seg->min_rowid = mn;
    seg->max_rowid = mx;
    seg->rowids_sorted = sorted;
    seg->rowids_contiguous =
        sorted && (static_cast<uint64_t>(mx) - static_cast<uint64_t>(mn) + 1ULL == rowids.size());
  }

  const size_t n = rows.size();
  const size_t ncols = schema.columns.size();
  seg->columns.resize(ncols);

  for (size_t c = 0; c < ncols; ++c) {
    auto col = std::make_shared<AlignedColumnBuffer>();
    col->pool = pool_;
    col->row_count = n;

    uint8_t mask = 0;
    size_t nulls = 0;
    for (size_t r = 0; r < n; ++r) {
      const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
      mask |= v.storage_class_bit();
      if (v.type == ValueType::kNull) ++nulls;
      if (v.type == ValueType::kInt64) {
        if (v.i64 < col->min_i64) col->min_i64 = v.i64;
        if (v.i64 > col->max_i64) col->max_i64 = v.i64;
      } else if (v.type == ValueType::kDouble) {
        if (v.f64 < col->min_f64) col->min_f64 = v.f64;
        if (v.f64 > col->max_f64) col->max_f64 = v.f64;
      }
    }
    col->type_mask = mask;
    col->null_count = nulls;

    uint8_t non_null = mask & ~static_cast<uint8_t>(LTAP_TYPE_NULL);
    ValueType phys = schema.columns[c].declared_type;
    if (non_null == LTAP_TYPE_INT) phys = ValueType::kInt64;
    else if (non_null == LTAP_TYPE_REAL || non_null == (LTAP_TYPE_INT | LTAP_TYPE_REAL)) phys = ValueType::kDouble;
    else if (non_null == LTAP_TYPE_TEXT) phys = ValueType::kText;
    else if (non_null == LTAP_TYPE_BLOB) phys = ValueType::kBlob;
    else if (phys == ValueType::kNull) phys = ValueType::kInt64;
    col->physical_type = phys;

    // Validity bitmap (16 KB page-aligned)
    if (n > 0) {
      col->validity_bytes = (n + 7) / 8;
      col->validity = static_cast<uint8_t*>(pool_->allocate_aligned(col->validity_bytes, kPageAlign));
      if (col->validity) {
        std::memset(col->validity, 0, col->validity_bytes);
        for (size_t r = 0; r < n; ++r) {
          const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
          if (v.type != ValueType::kNull) {
            col->validity[r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
          }
        }
      }
    }

    if (n > 0 && phys == ValueType::kInt64) {
      col->data_bytes = n * sizeof(int64_t);
      auto* arr = static_cast<int64_t*>(pool_->allocate_aligned(col->data_bytes, kPageAlign));
      col->data = arr;
      for (size_t r = 0; r < n; ++r) {
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        arr[r] = (v.type == ValueType::kInt64) ? v.i64 : 0;
      }
      if (bitpack_l1 && nulls == 0) {
        int64_t base = 0;
        uint8_t bw = 64;
        size_t pbytes = bitpack_encode_i64(arr, n, base, bw, nullptr);
        if (bw < 48 && pbytes > 0) {
          col->packed_data = static_cast<uint8_t*>(pool_->allocate_aligned(pbytes, kPageAlign));
          if (col->packed_data) {
            bitpack_encode_i64(arr, n, base, bw, col->packed_data);
            col->packed_bytes = pbytes;
            col->for_base = base;
            col->bit_width = bw;
            col->is_bitpacked = true;
          }
        }
      }
    } else if (n > 0 && phys == ValueType::kDouble) {
      col->data_bytes = n * sizeof(double);
      auto* arr = static_cast<double*>(pool_->allocate_aligned(col->data_bytes, kPageAlign));
      col->data = arr;
      for (size_t r = 0; r < n; ++r) {
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        if (v.type == ValueType::kDouble) arr[r] = v.f64;
        else if (v.type == ValueType::kInt64) arr[r] = static_cast<double>(v.i64);
        else arr[r] = 0.0;
      }
    } else if (n > 0 && (phys == ValueType::kText || phys == ValueType::kBlob)) {
      col->offsets_bytes = (n + 1) * sizeof(int32_t);
      col->offsets = static_cast<int32_t*>(pool_->allocate_aligned(col->offsets_bytes, kPageAlign));
      size_t total_len = 0;
      for (size_t r = 0; r < n; ++r) {
        col->offsets[r] = static_cast<int32_t>(total_len);
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        if (v.type == ValueType::kText || v.type == ValueType::kBlob) total_len += v.str.size();
      }
      col->offsets[n] = static_cast<int32_t>(total_len);
      col->data_bytes = std::max<size_t>(1, total_len);
      auto* buf = static_cast<char*>(pool_->allocate_aligned(col->data_bytes, kPageAlign));
      col->data = buf;
      size_t pos = 0;
      for (size_t r = 0; r < n; ++r) {
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        if ((v.type == ValueType::kText || v.type == ValueType::kBlob) && !v.str.empty()) {
          std::memcpy(buf + pos, v.str.data(), v.str.size());
          pos += v.str.size();
        }
      }
    }
    seg->columns[c] = std::move(col);
  }
  return seg;
}

void LtapStore::ingest_initial_rows(const std::string& table_name,
                                    const std::vector<int64_t>& rowids,
                                    const std::vector<std::vector<RowValue>>& rows,
                                    uint64_t lsn) {
  std::lock_guard<std::mutex> lk(manifest_mu_);
  auto next = std::make_shared<Manifest>(*manifest_);
  auto it = next->tables.find(table_name);
  if (it == next->tables.end()) return;

  auto old_snap = it->second;
  auto new_snap = std::make_shared<TableSnapshot>(*old_snap);
  uint64_t eff_lsn =
      (lsn > next->snapshot_lsn) ? lsn : next_lsn_.fetch_add(1, std::memory_order_acq_rel);
  if (eff_lsn <= next->snapshot_lsn) eff_lsn = next->snapshot_lsn + 1;
  if (!rows.empty()) {
    auto seg = build_segment(new_snap->schema, rowids, rows, eff_lsn, /*bitpack_l1=*/true);
    new_snap->segments.push_back(std::make_shared<const SegmentEntry>(seg, nullptr));
    new_snap->total_live_rows += seg->num_rows;
    for (size_t c = 0; c < seg->columns.size(); ++c) {
      new_snap->combined_type_masks[c] |= seg->columns[c]->type_mask;
      if (seg->columns[c]->min_i64 < new_snap->global_min_i64[c])
        new_snap->global_min_i64[c] = seg->columns[c]->min_i64;
      if (seg->columns[c]->max_i64 > new_snap->global_max_i64[c])
        new_snap->global_max_i64[c] = seg->columns[c]->max_i64;
    }
  }
  next->tables[table_name] = new_snap;
  next->snapshot_lsn = eff_lsn;
  publish_manifest_locked(next);
  applied_lsn_.store(next->snapshot_lsn, std::memory_order_release);
  uint64_t cur_enq = latest_enqueued_lsn_.load(std::memory_order_relaxed);
  while (cur_enq < next->snapshot_lsn &&
         !latest_enqueued_lsn_.compare_exchange_weak(cur_enq, next->snapshot_lsn,
                                                     std::memory_order_acq_rel)) {
  }
  uint64_t cur_next = next_lsn_.load(std::memory_order_relaxed);
  while (cur_next <= next->snapshot_lsn &&
         !next_lsn_.compare_exchange_weak(cur_next, next->snapshot_lsn + 1,
                                          std::memory_order_acq_rel)) {
  }
}

uint64_t LtapStore::enqueue_committed_batch(CommittedBatch batch) {
  uint64_t lsn = 0;
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    // Assign LSN under queue_mu_ so applier order strictly matches LSN order.
    lsn = next_lsn_.fetch_add(1, std::memory_order_acq_rel);
    batch.lsn = lsn;
    uint64_t cur_enq = latest_enqueued_lsn_.load(std::memory_order_relaxed);
    while (cur_enq < lsn &&
           !latest_enqueued_lsn_.compare_exchange_weak(cur_enq, lsn,
                                                       std::memory_order_acq_rel)) {
    }
    pending_queue_.push_back(std::move(batch));
  }
  queue_cv_.notify_one();
  return lsn;
}

bool LtapStore::wait_for_lsn(uint64_t target_lsn, uint32_t timeout_ms) {
  if (applied_lsn_.load(std::memory_order_acquire) >= target_lsn) return true;
  std::unique_lock<std::mutex> lk(lsn_mu_);
  return lsn_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
    return applied_lsn_.load(std::memory_order_acquire) >= target_lsn;
  });
}

void LtapStore::applier_loop() {
  while (true) {
    std::vector<CommittedBatch> local;
    {
      std::unique_lock<std::mutex> lk(queue_mu_);
      queue_cv_.wait(lk, [&]() { return stop_ || !pending_queue_.empty(); });
      if (stop_ && pending_queue_.empty()) break;
      local.swap(pending_queue_);
    }
    for (const auto& batch : local) {
      {
        std::lock_guard<std::mutex> mlk(manifest_mu_);
        apply_batch_locked(batch);
      }
      epoch_mgr_.try_reclaim();
    }
  }
}

void LtapStore::apply_batch_locked(const CommittedBatch& batch) {
  auto next = std::make_shared<Manifest>(*manifest_);
  next->snapshot_lsn = std::max(next->snapshot_lsn, batch.lsn);
  next->wal_mx_frame = batch.wal_mx_frame;
  next->wal_salt1 = batch.wal_salt1;
  next->wal_salt2 = batch.wal_salt2;

  // Group deltas by table
  std::unordered_map<std::string, std::vector<const RowDelta*>> by_table;
  for (const auto& d : batch.deltas) by_table[d.table_name].push_back(&d);

  // CoW builder for per-segment 4 KB delete blocks: copies each touched block at most once per batch.
  struct MutableMaskBuilder {
    std::vector<std::shared_ptr<const SegmentDeleteMask::Block>> const_blocks;
    std::unordered_map<size_t, std::shared_ptr<SegmentDeleteMask::Block>> dirty_blocks;
    size_t deleted_count = 0;

    explicit MutableMaskBuilder(const SegmentDeleteMask* prev) {
      if (prev) {
        const_blocks = prev->blocks;
        deleted_count = prev->deleted_count;
      }
    }

    // Marks row_idx deleted. Returns true iff bit transitioned 0 -> 1.
    bool mark_deleted(size_t row_idx) {
      size_t bi = row_idx / SegmentDeleteMask::kRowsPerBlock;
      size_t rem = row_idx % SegmentDeleteMask::kRowsPerBlock;
      size_t wi = rem >> 6;
      uint64_t bit = 1ULL << (rem & 63u);

      if (bi >= const_blocks.size()) const_blocks.resize(bi + 1);
      auto dit = dirty_blocks.find(bi);
      if (dit == dirty_blocks.end()) {
        if (const_blocks[bi] && (const_blocks[bi]->bits[wi] & bit) != 0) {
          return false;  // already deleted
        }
        auto blk = const_blocks[bi]
                       ? std::make_shared<SegmentDeleteMask::Block>(*const_blocks[bi])
                       : std::make_shared<SegmentDeleteMask::Block>();
        blk->bits[wi] |= bit;
        dirty_blocks[bi] = std::move(blk);
        ++deleted_count;
        return true;
      }
      if ((dit->second->bits[wi] & bit) != 0) return false;
      dit->second->bits[wi] |= bit;
      ++deleted_count;
      return true;
    }

    std::shared_ptr<const SegmentDeleteMask> build() {
      auto out = std::make_shared<SegmentDeleteMask>();
      out->blocks = std::move(const_blocks);
      for (auto& [bi, blk] : dirty_blocks) {
        out->blocks[bi] = std::move(blk);
      }
      out->deleted_count = deleted_count;
      return out;
    }
  };

  for (auto& [tname, deltas] : by_table) {
    auto it = next->tables.find(tname);
    if (it == next->tables.end()) continue;
    auto new_snap = std::make_shared<TableSnapshot>(*it->second);

    // Step 1: Intra-batch delta coalescing (last-write-wins per rowid).
    // Handles UPDATE×2, INSERT->DELETE, DELETE->INSERT (rowid reuse), and old_rowid != new_rowid.
    std::unordered_set<int64_t> deleted_prior;
    std::map<int64_t, std::vector<RowValue>> batch_live;
    for (const RowDelta* d : deltas) {
      if (d->op == DeltaOp::kDelete) {
        if (batch_live.erase(d->old_rowid) == 0) {
          deleted_prior.insert(d->old_rowid);
        }
      } else if (d->op == DeltaOp::kUpdate) {
        if (batch_live.erase(d->old_rowid) == 0) {
          deleted_prior.insert(d->old_rowid);
        }
        if (d->new_rowid != d->old_rowid) {
          deleted_prior.insert(d->new_rowid);
        }
        batch_live[d->new_rowid] = d->new_values;
      } else if (d->op == DeltaOp::kInsert) {
        // Tombstone any prior-segment row with the same rowid (e.g. INSERT OR REPLACE).
        // For normal monotonic inserts, find_row_offset() rejects rowid > max_rowid in O(1).
        deleted_prior.insert(d->new_rowid);
        batch_live[d->new_rowid] = d->new_values;
      }
    }

    // Step 2: Apply deleted_prior to pre-existing segments newest-to-oldest (O(1)/O(log N)).
    std::unordered_map<size_t, MutableMaskBuilder> touched_masks;
    for (int64_t rid : deleted_prior) {
      for (size_t s = new_snap->segments.size(); s-- > 0;) {
        const auto& entry = new_snap->segments[s];
        size_t off = entry->base->find_row_offset(rid);
        if (off == SIZE_MAX) continue;
        auto mit = touched_masks.find(s);
        if (mit == touched_masks.end()) {
          mit = touched_masks.emplace(s, MutableMaskBuilder(entry->mask.get())).first;
        }
        if (mit->second.mark_deleted(off)) {
          if (new_snap->total_live_rows > 0) --new_snap->total_live_rows;
        }
        break;  // Only the newest version of `rid` in prior segments can be live.
      }
    }
    for (auto& [s, builder] : touched_masks) {
      new_snap->segments[s] =
          std::make_shared<const SegmentEntry>(new_snap->segments[s]->base, builder.build());
    }

    // Step 3: Append new sorted L0 segment for surviving batch_live rows.
    if (!batch_live.empty()) {
      std::vector<int64_t> ins_rowids;
      std::vector<std::vector<RowValue>> ins_rows;
      ins_rowids.reserve(batch_live.size());
      ins_rows.reserve(batch_live.size());
      for (auto& [rid, vals] : batch_live) {
        ins_rowids.push_back(rid);
        ins_rows.push_back(std::move(vals));
      }
      auto seg = build_segment(new_snap->schema, ins_rowids, ins_rows, batch.lsn, /*bitpack_l1=*/false);
      new_snap->segments.push_back(std::make_shared<const SegmentEntry>(seg, nullptr));
      new_snap->total_live_rows += seg->num_rows;
      for (size_t c = 0; c < seg->columns.size(); ++c) {
        new_snap->combined_type_masks[c] |= seg->columns[c]->type_mask;
        if (seg->columns[c]->min_i64 < new_snap->global_min_i64[c])
          new_snap->global_min_i64[c] = seg->columns[c]->min_i64;
        if (seg->columns[c]->max_i64 > new_snap->global_max_i64[c])
          new_snap->global_max_i64[c] = seg->columns[c]->max_i64;
      }
    }
    next->tables[tname] = new_snap;
  }

  publish_manifest_locked(next);
  applied_lsn_.store(next->snapshot_lsn, std::memory_order_release);
  lsn_cv_.notify_all();
}

void LtapStore::compact_now(const std::string& table_name) {
  std::lock_guard<std::mutex> lk(manifest_mu_);
  auto next = std::make_shared<Manifest>(*manifest_);
  for (auto& [tname, snap_ptr] : next->tables) {
    if (!table_name.empty() && tname != table_name) continue;
    if (snap_ptr->segments.size() <= 1 && !snap_ptr->has_deletes()) continue;

    // Keep only live rows using per-segment delete masks (O(1) bit check, no hash probes).
    std::vector<int64_t> live_rowids;
    std::vector<std::vector<RowValue>> live_rows;
    std::unordered_set<int64_t> seen;

    for (auto seg_it = snap_ptr->segments.rbegin(); seg_it != snap_ptr->segments.rend(); ++seg_it) {
      const auto& entry = *seg_it;
      const auto& seg = entry->base;
      const SegmentDeleteMask* mask = entry->mask.get();
      if (mask && mask->deleted_count >= seg->num_rows) continue;
      for (size_t r = seg->num_rows; r-- > 0;) {
        if (mask && mask->is_deleted(r)) continue;
        int64_t rid = seg->rowids[r];
        if (!seen.insert(rid).second) continue;
        live_rowids.push_back(rid);
        std::vector<RowValue> row(seg->columns.size());
        for (size_t c = 0; c < seg->columns.size(); ++c) {
          const auto& col = seg->columns[c];
          bool valid = col->validity && ((col->validity[r >> 3] >> (r & 7u)) & 1u);
          if (!valid) {
            row[c] = RowValue::make_null();
          } else if (col->physical_type == ValueType::kInt64) {
            row[c] = RowValue::make_int(static_cast<const int64_t*>(col->data)[r]);
          } else if (col->physical_type == ValueType::kDouble) {
            row[c] = RowValue::make_double(static_cast<const double*>(col->data)[r]);
          } else if (col->physical_type == ValueType::kText || col->physical_type == ValueType::kBlob) {
            int32_t s = col->offsets[r], e = col->offsets[r + 1];
            std::string val(static_cast<const char*>(col->data) + s, static_cast<size_t>(e - s));
            row[c] = (col->physical_type == ValueType::kText) ? RowValue::make_text(std::move(val))
                                                              : RowValue::make_blob(std::move(val));
          }
        }
        live_rows.push_back(std::move(row));
      }
    }

    // Sort live rows by rowid so compacted L1 preserves O(1)/O(log N) future delete lookups.
    if (live_rowids.size() > 1) {
      std::vector<size_t> perm(live_rowids.size());
      std::iota(perm.begin(), perm.end(), 0);
      std::sort(perm.begin(), perm.end(),
                [&](size_t a, size_t b) { return live_rowids[a] < live_rowids[b]; });
      std::vector<int64_t> sorted_rids;
      std::vector<std::vector<RowValue>> sorted_rows;
      sorted_rids.reserve(live_rowids.size());
      sorted_rows.reserve(live_rows.size());
      for (size_t idx : perm) {
        sorted_rids.push_back(live_rowids[idx]);
        sorted_rows.push_back(std::move(live_rows[idx]));
      }
      live_rowids = std::move(sorted_rids);
      live_rows = std::move(sorted_rows);
    }

    auto compacted = std::make_shared<TableSnapshot>();
    compacted->schema = snap_ptr->schema;
    compacted->schema_epoch = snap_ptr->schema_epoch;
    compacted->combined_type_masks.assign(compacted->schema.columns.size(), 0);
    compacted->global_min_i64.assign(compacted->schema.columns.size(), INT64_MAX);
    compacted->global_max_i64.assign(compacted->schema.columns.size(), INT64_MIN);
    if (!live_rows.empty()) {
      auto l1 = build_segment(compacted->schema, live_rowids, live_rows, next->snapshot_lsn, true);
      compacted->segments.push_back(std::make_shared<const SegmentEntry>(l1, nullptr));
      compacted->total_live_rows = l1->num_rows;
      for (size_t c = 0; c < l1->columns.size(); ++c) {
        compacted->combined_type_masks[c] |= l1->columns[c]->type_mask;
        compacted->global_min_i64[c] = l1->columns[c]->min_i64;
        compacted->global_max_i64[c] = l1->columns[c]->max_i64;
      }
    }
    next->tables[tname] = compacted;
  }
  publish_manifest_locked(next);
  epoch_mgr_.try_reclaim();
}

void LtapStore::invalidate_all_tables() {
  {
    std::lock_guard<std::mutex> lk(manifest_mu_);
    auto next = std::make_shared<Manifest>();
    next->snapshot_lsn = std::max(manifest_->snapshot_lsn + 1,
                                  next_lsn_.fetch_add(1, std::memory_order_acq_rel));
    next->schema_epoch = manifest_->schema_epoch + 1;
    publish_manifest_locked(next);
  }
  epoch_mgr_.try_reclaim();
}

std::shared_ptr<const Manifest> LtapStore::current_manifest() const {
  std::lock_guard<std::mutex> lk(manifest_mu_);
  return manifest_;
}

SnapshotPin LtapStore::pin_current_snapshot() {
  std::shared_ptr<const Manifest> m;
  {
    std::lock_guard<std::mutex> lk(manifest_mu_);
    m = manifest_;
  }
  {
    std::lock_guard<std::mutex> plk(pin_registry_->mu);
    auto& entry = pin_registry_->active[m->snapshot_lsn];
    if (entry.refcount == 0) entry.manifest = m;
    ++entry.refcount;
  }
  return SnapshotPin(pin_registry_, std::move(m));
}

std::shared_ptr<const Manifest> LtapStore::resolve_manifest_for_lsn(uint64_t snapshot_lsn) const {
  // Check pinned snapshots FIRST so LSN 0 and same-LSN schema/invalidation publishes never tear.
  {
    std::lock_guard<std::mutex> plk(pin_registry_->mu);
    auto it = pin_registry_->active.find(snapshot_lsn);
    if (it != pin_registry_->active.end()) {
      return it->second.manifest;
    }
  }
  std::lock_guard<std::mutex> lk(manifest_mu_);
  if (snapshot_lsn == 0 || snapshot_lsn == manifest_->snapshot_lsn) {
    return manifest_;
  }
  for (auto hit = manifest_history_.rbegin(); hit != manifest_history_.rend(); ++hit) {
    if ((*hit)->snapshot_lsn == snapshot_lsn) {
      return *hit;
    }
  }
  return nullptr;  // Fail closed on unknown/evicted snapshot_lsn
}

void LtapStore::record_oltp_latency_us(uint64_t us) {
  uint64_t cur = oltp_ema_us_.load(std::memory_order_relaxed);
  uint64_t next = (cur * 7 + us) / 8;
  oltp_ema_us_.store(next, std::memory_order_relaxed);
}

bool LtapStore::is_oltp_under_pressure() const {
  return oltp_ema_us_.load(std::memory_order_relaxed) >
         (oltp_baseline_us_.load(std::memory_order_relaxed) * 3) / 2;
}

// ---------------------------------------------------------------------------
// Zero-Copy Arrow C Data Interface Export (ArrowArrayStream)
// ---------------------------------------------------------------------------
namespace {

struct TableArrowStreamState {
  std::shared_ptr<const TableSnapshot> snap;
  std::shared_ptr<MemoryPool> pool;
  std::vector<ValueType> resolved_types;
  size_t seg_idx = 0;
  std::string last_err;
};

struct RowRun {
  size_t start = 0;
  size_t len = 0;
};

static std::vector<RowRun> build_live_runs(size_t num_rows, const SegmentDeleteMask* mask) {
  std::vector<RowRun> runs;
  if (num_rows == 0) return runs;
  if (!mask || mask->deleted_count == 0) {
    runs.push_back(RowRun{0, num_rows});
    return runs;
  }

  auto append_run = [&](size_t start, size_t len) {
    if (len == 0) return;
    if (!runs.empty() && runs.back().start + runs.back().len == start) {
      runs.back().len += len;
    } else {
      runs.push_back(RowRun{start, len});
    }
  };

  size_t num_blocks = (num_rows + SegmentDeleteMask::kRowsPerBlock - 1) /
                      SegmentDeleteMask::kRowsPerBlock;
  for (size_t bi = 0; bi < num_blocks; ++bi) {
    size_t block_start = bi * SegmentDeleteMask::kRowsPerBlock;
    size_t block_len = std::min(SegmentDeleteMask::kRowsPerBlock, num_rows - block_start);
    if (bi >= mask->blocks.size() || !mask->blocks[bi]) {
      append_run(block_start, block_len);
      continue;
    }
    const auto& blk = *mask->blocks[bi];
    size_t num_words = (block_len + 63) / 64;
    for (size_t wi = 0; wi < num_words; ++wi) {
      size_t word_start = block_start + (wi << 6);
      size_t word_len = std::min<size_t>(64, num_rows - word_start);
      uint64_t valid_mask = (word_len == 64) ? ~0ULL : ((1ULL << word_len) - 1ULL);
      uint64_t live_word = (~blk.bits[wi]) & valid_mask;
      if (live_word == 0) continue;
      if (live_word == valid_mask) {
        append_run(word_start, word_len);
        continue;
      }
      while (live_word != 0) {
        unsigned tz = static_cast<unsigned>(std::countr_zero(live_word));
        uint64_t shifted = live_word >> tz;
        unsigned run_len = static_cast<unsigned>(std::countr_one(shifted));
        append_run(word_start + tz, run_len);
        if (tz + run_len >= 64) break;
        live_word &= ~(((1ULL << run_len) - 1ULL) << tz);
      }
    }
  }
  return runs;
}

static std::shared_ptr<const ColumnarSegment> filter_and_coerce_segment(
    const std::shared_ptr<MemoryPool>& pool, const ColumnarSegment& base,
    const SegmentDeleteMask* mask, const std::vector<ValueType>& resolved_types) {
  auto runs = build_live_runs(base.num_rows, mask);
  size_t live_count = 0;
  for (const auto& run : runs) live_count += run.len;
  if (live_count == 0) return nullptr;

  auto out = std::make_shared<ColumnarSegment>();
  out->segment_id = base.segment_id;
  out->min_lsn = base.min_lsn;
  out->max_lsn = base.max_lsn;
  out->is_l1_compressed = false;
  out->num_rows = live_count;

  const size_t ncols = base.columns.size();
  out->columns.resize(ncols);

  for (size_t c = 0; c < ncols; ++c) {
    const auto& src = *base.columns[c];
    ValueType target = (c < resolved_types.size()) ? resolved_types[c] : src.physical_type;

    auto dst = std::make_shared<AlignedColumnBuffer>();
    dst->pool = pool;
    dst->physical_type = target;
    dst->type_mask = src.type_mask;
    dst->row_count = live_count;

    // 1. Validity bitmap (16 KB page-aligned)
    dst->validity_bytes = (live_count + 7) / 8;
    dst->validity = static_cast<uint8_t*>(pool->allocate_aligned(dst->validity_bytes, kPageAlign));
    if (!dst->validity) return nullptr;

    if (src.null_count == 0 && src.validity) {
      std::memset(dst->validity, 0xFF, dst->validity_bytes);
      dst->null_count = 0;
    } else {
      std::memset(dst->validity, 0, dst->validity_bytes);
      size_t out_r = 0;
      size_t nulls = 0;
      for (const auto& run : runs) {
        for (size_t i = 0; i < run.len; ++i) {
          size_t sr = run.start + i;
          bool valid = src.validity && ((src.validity[sr >> 3] >> (sr & 7u)) & 1u);
          if (valid) {
            dst->validity[out_r >> 3] |= static_cast<uint8_t>(1u << (out_r & 7u));
          } else {
            ++nulls;
          }
          ++out_r;
        }
      }
      dst->null_count = nulls;
    }

    // 2. Column data buffers with contiguous-run bulk memcpy & schema type coercion
    if (target == ValueType::kInt64) {
      dst->data_bytes = live_count * sizeof(int64_t);
      auto* arr = static_cast<int64_t*>(pool->allocate_aligned(dst->data_bytes, kPageAlign));
      if (!arr) return nullptr;
      dst->data = arr;
      if (src.physical_type == ValueType::kInt64 && src.data) {
        const auto* src_arr = static_cast<const int64_t*>(src.data);
        size_t pos = 0;
        for (const auto& run : runs) {
          std::memcpy(arr + pos, src_arr + run.start, run.len * sizeof(int64_t));
          pos += run.len;
        }
      } else {
        std::memset(arr, 0, dst->data_bytes);
      }
    } else if (target == ValueType::kDouble) {
      dst->data_bytes = live_count * sizeof(double);
      auto* arr = static_cast<double*>(pool->allocate_aligned(dst->data_bytes, kPageAlign));
      if (!arr) return nullptr;
      dst->data = arr;
      if (src.physical_type == ValueType::kDouble && src.data) {
        const auto* src_arr = static_cast<const double*>(src.data);
        size_t pos = 0;
        for (const auto& run : runs) {
          std::memcpy(arr + pos, src_arr + run.start, run.len * sizeof(double));
          pos += run.len;
        }
      } else if (src.physical_type == ValueType::kInt64 && src.data) {
        const auto* src_arr = static_cast<const int64_t*>(src.data);
        size_t pos = 0;
        for (const auto& run : runs) {
          for (size_t i = 0; i < run.len; ++i) {
            arr[pos++] = static_cast<double>(src_arr[run.start + i]);
          }
        }
      } else {
        std::memset(arr, 0, dst->data_bytes);
      }
    } else if (target == ValueType::kText || target == ValueType::kBlob) {
      dst->offsets_bytes = (live_count + 1) * sizeof(int32_t);
      dst->offsets = static_cast<int32_t*>(pool->allocate_aligned(dst->offsets_bytes, kPageAlign));
      if (!dst->offsets) return nullptr;

      if ((src.physical_type == ValueType::kText || src.physical_type == ValueType::kBlob) &&
          src.offsets && src.data) {
        size_t total_bytes = 0;
        for (const auto& run : runs) {
          total_bytes += static_cast<size_t>(
              src.offsets[run.start + run.len] - src.offsets[run.start]);
        }
        dst->data_bytes = std::max<size_t>(1, total_bytes);
        auto* buf = static_cast<char*>(pool->allocate_aligned(dst->data_bytes, kPageAlign));
        if (!buf) return nullptr;
        dst->data = buf;

        const auto* src_buf = static_cast<const char*>(src.data);
        size_t out_r = 0;
        int32_t dst_byte_pos = 0;
        for (const auto& run : runs) {
          int32_t run_src_start = src.offsets[run.start];
          int32_t run_src_end = src.offsets[run.start + run.len];
          int32_t delta = dst_byte_pos - run_src_start;
          for (size_t i = 0; i < run.len; ++i) {
            dst->offsets[out_r++] = src.offsets[run.start + i] + delta;
          }
          size_t run_bytes = static_cast<size_t>(run_src_end - run_src_start);
          if (run_bytes > 0) {
            std::memcpy(buf + dst_byte_pos, src_buf + run_src_start, run_bytes);
            dst_byte_pos += static_cast<int32_t>(run_bytes);
          }
        }
        dst->offsets[live_count] = dst_byte_pos;
      } else {
        std::memset(dst->offsets, 0, dst->offsets_bytes);
        dst->data_bytes = 1;
        dst->data = pool->allocate_aligned(1, kPageAlign);
        if (!dst->data) return nullptr;
        std::memset(dst->data, 0, 1);
      }
    }
    out->columns[c] = std::move(dst);
  }
  return out;
}

static const char* value_type_to_arrow_format(ValueType t) {
  switch (t) {
    case ValueType::kInt64:  return "l";
    case ValueType::kDouble: return "g";
    case ValueType::kText:   return "u";
    case ValueType::kBlob:   return "z";
    default:                 return "l";
  }
}

static void release_schema_tree(ArrowSchema* s) {
  if (!s || !s->release) return;
  if (s->children) {
    for (int64_t i = 0; i < s->n_children; ++i) {
      if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
      delete s->children[i];
    }
    delete[] s->children;
  }
  delete[] const_cast<char*>(s->name);
  s->release = nullptr;
}

struct ChildArrayHolder {
  std::shared_ptr<const ColumnarSegment> seg;
  const void* buffers[3];
};

static void release_child_array(ArrowArray* a) {
  if (!a || !a->release) return;
  delete static_cast<ChildArrayHolder*>(a->private_data);
  a->release = nullptr;
}

struct StructArrayHolder {
  std::shared_ptr<const ColumnarSegment> seg;
  ArrowArray** children = nullptr;
  int64_t n_children = 0;
  const void* buffers[1] = {nullptr};
};

static void release_struct_array(ArrowArray* a) {
  if (!a || !a->release) return;
  auto* h = static_cast<StructArrayHolder*>(a->private_data);
  if (h) {
    for (int64_t i = 0; i < h->n_children; ++i) {
      if (h->children[i] && h->children[i]->release) h->children[i]->release(h->children[i]);
      delete h->children[i];
    }
    delete[] h->children;
    delete h;
  }
  a->release = nullptr;
}

static int stream_get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
  auto* st = static_cast<TableArrowStreamState*>(stream->private_data);
  const auto& cols = st->snap->schema.columns;
  std::memset(out, 0, sizeof(*out));
  out->format = "+s";
  out->n_children = static_cast<int64_t>(cols.size());
  out->children = new ArrowSchema*[cols.size()];
  for (size_t i = 0; i < cols.size(); ++i) {
    auto* c = new ArrowSchema();
    std::memset(c, 0, sizeof(*c));
    ValueType vt = (i < st->resolved_types.size()) ? st->resolved_types[i] : ValueType::kInt64;
    c->format = value_type_to_arrow_format(vt);
    char* name_copy = new char[cols[i].name.size() + 1];
    std::memcpy(name_copy, cols[i].name.c_str(), cols[i].name.size() + 1);
    c->name = name_copy;
    c->flags = ARROW_FLAG_NULLABLE;
    c->release = release_schema_tree;
    out->children[i] = c;
  }
  out->release = release_schema_tree;
  return 0;
}

static int stream_get_next(ArrowArrayStream* stream, ArrowArray* out) {
  auto* st = static_cast<TableArrowStreamState*>(stream->private_data);
  std::memset(out, 0, sizeof(*out));

  while (st->seg_idx < st->snap->segments.size()) {
    const auto& entry = st->snap->segments[st->seg_idx++];
    const auto& base = entry->base;
    size_t del_cnt = entry->mask ? entry->mask->deleted_count : 0;
    if (base->num_rows == 0 || del_cnt >= base->num_rows) {
      continue;  // O(1) skip for empty or fully-deleted segments (never emit 0-row batch)
    }

    const size_t ncols = base->columns.size();
    bool needs_coercion = false;
    for (size_t c = 0; c < ncols; ++c) {
      if (c < st->resolved_types.size() &&
          base->columns[c]->physical_type != st->resolved_types[c]) {
        needs_coercion = true;
        break;
      }
    }

    std::shared_ptr<const ColumnarSegment> seg;
    if (del_cnt == 0 && !needs_coercion) {
      // 100% zero-copy fast path: 0 locks, 0 allocations, 0 copies
      seg = base;
    } else {
      // Dirty or type-coerced segment: check lazy cached_filtered first to avoid double-processing
      if (entry->has_filtered.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(entry->filter_mu);
        if (entry->cached_filtered && entry->cached_resolved_types == st->resolved_types) {
          seg = entry->cached_filtered;
        }
      }
      if (!seg) {
        auto filtered = filter_and_coerce_segment(
            st->pool, *base, entry->mask.get(), st->resolved_types);
        if (!filtered) {
          st->last_err = "MemoryPool OOM filtering segment";
          return -1;
        }
        if (!st->pool->should_spill()) {
          std::lock_guard<std::mutex> lk(entry->filter_mu);
          if (!entry->cached_filtered || entry->cached_resolved_types != st->resolved_types) {
            entry->cached_filtered = filtered;
            entry->cached_resolved_types = st->resolved_types;
            entry->has_filtered.store(true, std::memory_order_release);
          } else {
            filtered = entry->cached_filtered;
          }
        }
        seg = std::move(filtered);
      }
    }

    auto* sh = new StructArrayHolder();
    sh->seg = seg;
    sh->n_children = static_cast<int64_t>(ncols);
    sh->children = new ArrowArray*[ncols];

    for (size_t c = 0; c < ncols; ++c) {
      const auto& col = seg->columns[c];
      auto* ca = new ArrowArray();
      std::memset(ca, 0, sizeof(*ca));
      auto* ch = new ChildArrayHolder();
      ch->seg = seg;
      ca->length = static_cast<int64_t>(col->row_count);
      ca->null_count = static_cast<int64_t>(col->null_count);
      ca->offset = 0;
      if (col->physical_type == ValueType::kText || col->physical_type == ValueType::kBlob) {
        ca->n_buffers = 3;
        ch->buffers[0] = col->validity;
        ch->buffers[1] = col->offsets;
        ch->buffers[2] = col->data;
      } else {
        ca->n_buffers = 2;
        ch->buffers[0] = col->validity;
        ch->buffers[1] = col->data;
      }
      ca->buffers = ch->buffers;
      ca->private_data = ch;
      ca->release = release_child_array;
      sh->children[c] = ca;
    }

    out->length = static_cast<int64_t>(seg->num_rows);
    out->null_count = 0;
    out->offset = 0;
    out->n_buffers = 1;
    out->buffers = sh->buffers;
    out->n_children = static_cast<int64_t>(ncols);
    out->children = sh->children;
    out->private_data = sh;
    out->release = release_struct_array;
    return 0;
  }

  return 0;  // End of stream (out->release == nullptr)
}

static const char* stream_get_last_error(ArrowArrayStream* stream) {
  auto* st = static_cast<TableArrowStreamState*>(stream->private_data);
  return st ? st->last_err.c_str() : "";
}

static void stream_release(ArrowArrayStream* stream) {
  if (!stream || !stream->release) return;
  delete static_cast<TableArrowStreamState*>(stream->private_data);
  stream->release = nullptr;
}

}  // namespace

int LtapStore::export_table_arrow_stream(const std::string& table_name,
                                         uint64_t snapshot_lsn,
                                         ArrowArrayStream* out_stream) const {
  auto m = resolve_manifest_for_lsn(snapshot_lsn);
  if (!m) return -1;
  auto it = m->tables.find(table_name);
  if (it == m->tables.end()) return -1;
  auto* st = new TableArrowStreamState();
  st->snap = it->second;
  st->pool = pool_;
  const size_t ncols = st->snap->schema.columns.size();
  st->resolved_types.resize(ncols, ValueType::kInt64);
  for (size_t i = 0; i < ncols; ++i) {
    bool safe = false;
    st->resolved_types[i] = st->snap->resolve_static_type(i, &safe);
  }
  out_stream->get_schema = stream_get_schema;
  out_stream->get_next = stream_get_next;
  out_stream->get_last_error = stream_get_last_error;
  out_stream->release = stream_release;
  out_stream->private_data = st;
  return 0;
}

int LtapStore::c_open_table_stream(void* ctx, const char* table_name,
                                   uint64_t snapshot_lsn,
                                   ArrowArrayStream* out_stream) {
  if (!ctx || !table_name || !out_stream) return -1;
  return static_cast<const LtapStore*>(ctx)->export_table_arrow_stream(
      table_name, snapshot_lsn, out_stream);
}

}  // namespace ltap
