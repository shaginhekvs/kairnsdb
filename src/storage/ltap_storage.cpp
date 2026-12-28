#include "ltap_storage.hpp"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <iterator>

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
bool TableSnapshot::arrow_layout_compatible() const {
  for (size_t i = 0; i < schema.columns.size(); ++i) {
    bool safe = false;
    const auto type = resolve_static_type(i, &safe);
    if (!safe) return false;
    // A single Arrow stream advertises one layout across all its batches.
    for (const auto& seg : segments)
      if (seg->columns[i]->physical_type != type) return false;
  }
  return true;
}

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
// LtapStore Implementation
// ---------------------------------------------------------------------------
void DeleteVector::add_positions(size_t segment, std::vector<size_t>& added) {
  const auto& previous = positions(segment);
  std::sort(added.begin(), added.end());
  auto pool = lists_.get_allocator().pool;
  auto merged = std::allocate_shared<Positions>(PoolAllocator<Positions>(pool),
                                                 PoolAllocator<size_t>(pool));
  merged->reserve(previous.size() + added.size());
  // The live index only hands out a given physical position once.
  std::merge(previous.begin(), previous.end(), added.begin(), added.end(),
             std::back_inserter(*merged));
  lists_[segment] = std::move(merged);
  count_ += added.size();
}

LtapStore::LtapStore(size_t memory_limit_bytes) : pool_(std::make_shared<MemoryPool>(memory_limit_bytes)) {
  manifest_ = std::make_shared<Manifest>();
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

// Snapshot readers retain their own shared reference. Explicit epoch guards
// also protect callers until they leave. Run callbacks outside manifest_mu_.
void LtapStore::publish_locked(std::shared_ptr<const Manifest> next) {
  auto previous = std::move(manifest_);
  manifest_ = std::move(next);
  epoch_mgr_.retire([previous = std::move(previous)]() mutable { previous.reset(); });
  epoch_mgr_.advance_epoch();
}

void LtapStore::mark_applied(uint64_t lsn) {
  {
    std::lock_guard<std::mutex> lk(lsn_mu_);
    applied_lsn_.store(lsn, std::memory_order_release);
  }
  lsn_cv_.notify_all();
}

void LtapStore::register_table(const TableSchema& schema) {
  std::unique_lock<std::mutex> lk(manifest_mu_);
  auto next = std::make_shared<Manifest>(*manifest_);
  auto snap = std::make_shared<TableSnapshot>();
  snap->schema = schema;
  snap->schema_epoch = next->schema_epoch;
  snap->deleted_rowids = std::make_shared<DeleteVector>(pool_);
  snap->combined_type_masks.assign(schema.columns.size(), 0);
  snap->global_min_i64.assign(schema.columns.size(), INT64_MAX);
  snap->global_max_i64.assign(schema.columns.size(), INT64_MIN);
  next->tables[schema.name] = snap;
  live_rows_.erase(schema.name);
  live_rows_.try_emplace(schema.name, IndexAllocator(pool_));
  publish_locked(next);
  lk.unlock();
  epoch_mgr_.try_reclaim();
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

  const size_t n = rows.size();
  const size_t ncols = schema.columns.size();
  seg->columns.resize(ncols);
  auto required = [&](size_t bytes) {
    auto* data = pool_->allocate_aligned(bytes);
    if (!data) throw std::bad_alloc();
    return data;
  };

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
      col->validity = static_cast<uint8_t*>(required(col->validity_bytes));
      std::memset(col->validity, 0, col->validity_bytes);
      for (size_t r = 0; r < n; ++r) {
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        if (v.type != ValueType::kNull) {
          col->validity[r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
        }
      }
    }

    if (n > 0 && phys == ValueType::kInt64) {
      col->data_bytes = n * sizeof(int64_t);
      auto* arr = static_cast<int64_t*>(required(col->data_bytes));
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
      auto* arr = static_cast<double*>(required(col->data_bytes));
      col->data = arr;
      for (size_t r = 0; r < n; ++r) {
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        if (v.type == ValueType::kDouble) arr[r] = v.f64;
        else if (v.type == ValueType::kInt64) arr[r] = static_cast<double>(v.i64);
        else arr[r] = 0.0;
      }
    } else if (n > 0 && (phys == ValueType::kText || phys == ValueType::kBlob)) {
      col->offsets_bytes = (n + 1) * sizeof(int32_t);
      col->offsets = static_cast<int32_t*>(required(col->offsets_bytes));
      size_t total_len = 0;
      for (size_t r = 0; r < n; ++r) {
        col->offsets[r] = static_cast<int32_t>(total_len);
        const RowValue& v = (c < rows[r].size()) ? rows[r][c] : RowValue::make_null();
        if (v.type == ValueType::kText || v.type == ValueType::kBlob) total_len += v.str.size();
      }
      col->offsets[n] = static_cast<int32_t>(total_len);
      col->data_bytes = std::max<size_t>(1, total_len);
      auto* buf = static_cast<char*>(required(col->data_bytes));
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
  std::unique_lock<std::mutex> lk(manifest_mu_);
  auto next = std::make_shared<Manifest>(*manifest_);
  auto it = next->tables.find(table_name);
  if (it == next->tables.end()) return;

  try {
    auto& index = live_rows_.at(table_name);
    bool valid = rowids.size() == rows.size();
    for (size_t r = 0; valid && r < rowids.size(); ++r)
      valid = index.emplace(rowids[r], Location{it->second->segments.size(), r}).second;
    if (!valid) {
      // A partial or ambiguous mapping cannot be used for future updates.
      live_rows_.erase(table_name);
      next->tables.erase(it);
      publish_locked(next);
      lk.unlock();
      epoch_mgr_.try_reclaim();
      return;
    }
    auto old_snap = it->second;
    auto new_snap = std::make_shared<TableSnapshot>(*old_snap);
    auto seg = build_segment(new_snap->schema, rowids, rows, lsn, /*bitpack_l1=*/true);
    new_snap->segments.push_back(seg);
    new_snap->total_live_rows += seg->num_rows;
    for (size_t c = 0; c < seg->columns.size(); ++c) {
      new_snap->combined_type_masks[c] |= seg->columns[c]->type_mask;
      if (seg->columns[c]->min_i64 < new_snap->global_min_i64[c])
        new_snap->global_min_i64[c] = seg->columns[c]->min_i64;
      if (seg->columns[c]->max_i64 > new_snap->global_max_i64[c])
        new_snap->global_max_i64[c] = seg->columns[c]->max_i64;
    }
    next->tables[table_name] = new_snap;
    if (lsn > next->snapshot_lsn) next->snapshot_lsn = lsn;
    publish_locked(next);
    uint64_t cur_next = next_lsn_.load(std::memory_order_relaxed);
    while (cur_next <= next->snapshot_lsn &&
           !next_lsn_.compare_exchange_weak(cur_next, next->snapshot_lsn + 1,
                                            std::memory_order_acq_rel)) {
    }
    mark_applied(next->snapshot_lsn);
  } catch (const std::bad_alloc&) {
    // Never leave a partially indexed table eligible for acceleration.
    live_rows_.erase(table_name);
    next->tables.erase(table_name);
    publish_locked(next);
  }
  lk.unlock();
  epoch_mgr_.try_reclaim();
}

uint64_t LtapStore::enqueue_committed_batch(CommittedBatch batch) {
  uint64_t lsn;
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    // The order of assignment must match the order seen by the applier.
    lsn = next_lsn_.fetch_add(1, std::memory_order_acq_rel);
    batch.lsn = lsn;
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
      std::unique_lock<std::mutex> mlk(manifest_mu_);
      try {
        apply_batch_locked(batch);
      } catch (const std::bad_alloc&) {
        // SQLite already committed. Drop the cache, including any partially
        // updated indexes, and let subsequent reads fall back to SQLite.
        invalidate_locked(batch.lsn);
      }
      mark_applied(manifest_->snapshot_lsn);
      mlk.unlock();
      // A burst of queued commits must not pin every intermediate manifest.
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

  for (auto& [tname, deltas] : by_table) {
    auto it = next->tables.find(tname);
    if (it == next->tables.end()) continue;
    auto new_snap = std::make_shared<TableSnapshot>(*it->second);
    auto& index = live_rows_.at(tname);

    std::vector<int64_t> ins_rowids;
    std::vector<std::vector<RowValue>> ins_rows;
    // Collapse the transaction by physical key. A rowid move touches two
    // keys, and delete followed by reuse supersedes only older versions.
    std::unordered_set<int64_t> removed;
    std::unordered_map<int64_t, const RowDelta*> final_images;
    for (const RowDelta* d : deltas) {
      if (d->op != DeltaOp::kInsert && !final_images.erase(d->old_rowid))
        removed.insert(d->old_rowid);
      if (d->op != DeltaOp::kDelete) final_images[d->new_rowid] = d;
    }
    std::unordered_map<size_t, std::vector<size_t>> hidden;
    bool valid = true;
    for (auto rid : removed) {
      auto pos = index.find(rid);
      if (pos == index.end()) {
        valid = false;
        break;
      }
      hidden[pos->second.segment].push_back(pos->second.row);
      index.erase(pos);
    }
    for (const RowDelta* d : deltas) {
      if (d->op == DeltaOp::kDelete) continue;
      auto last = final_images.find(d->new_rowid);
      if (last == final_images.end() || last->second != d) continue;
      if (!index.emplace(d->new_rowid, Location{new_snap->segments.size(), ins_rows.size()}).second) {
        valid = false;
        break;
      }
      ins_rowids.push_back(d->new_rowid);
      ins_rows.push_back(d->new_values);
    }
    if (!valid) {
      live_rows_.erase(tname);
      next->tables.erase(it);
      continue;
    }
    if (!hidden.empty()) {
      auto updated = std::make_shared<DeleteVector>(*new_snap->deleted_rowids);
      for (auto& [segment, positions] : hidden) updated->add_positions(segment, positions);
      new_snap->deleted_rowids = std::move(updated);
    }
    new_snap->total_live_rows = index.size();
    if (!ins_rows.empty()) {
      auto seg = build_segment(new_snap->schema, ins_rowids, ins_rows, batch.lsn, /*bitpack_l1=*/false);
      new_snap->segments.push_back(seg);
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

  publish_locked(next);
}

void LtapStore::compact_now(const std::string& table_name) {
  std::unique_lock<std::mutex> lk(manifest_mu_);
  auto next = std::make_shared<Manifest>(*manifest_);
  for (auto& [tname, snap_ptr] : next->tables) {
    if (!table_name.empty() && tname != table_name) continue;
    if (snap_ptr->segments.size() <= 1 && snap_ptr->deleted_rowids->empty()) continue;
    // Rebuilding an unsafe column from its physical buffer can erase the
    // original type mask and integer bounds that keep the query on SQLite.
    if (!snap_ptr->arrow_layout_compatible()) continue;

    std::vector<int64_t> live_rowids;
    std::vector<std::vector<RowValue>> live_rows;
    for (size_t i = snap_ptr->segments.size(); i-- > 0;) {
      const auto& seg = snap_ptr->segments[i];
      const auto& hidden = snap_ptr->deleted_rowids->positions(i);
      size_t cursor = 0;
      for (size_t r = 0; r < seg->num_rows; ++r) {
        if (cursor < hidden.size() && hidden[cursor] == r) {
          ++cursor;
          continue;
        }
        live_rowids.push_back(seg->rowids[r]);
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

    auto compacted = std::make_shared<TableSnapshot>();
    compacted->schema = snap_ptr->schema;
    compacted->schema_epoch = snap_ptr->schema_epoch;
    compacted->deleted_rowids = std::make_shared<DeleteVector>(pool_);
    compacted->combined_type_masks.assign(compacted->schema.columns.size(), 0);
    compacted->global_min_i64.assign(compacted->schema.columns.size(), INT64_MAX);
    compacted->global_max_i64.assign(compacted->schema.columns.size(), INT64_MIN);
    if (!live_rows.empty()) {
      std::shared_ptr<ColumnarSegment> l1;
      try {
        l1 = build_segment(compacted->schema, live_rowids, live_rows, next->snapshot_lsn, true);
      } catch (const std::bad_alloc&) {
        // Opportunistic compaction can wait until readers release buffers.
        continue;
      }
      compacted->segments.push_back(l1);
      compacted->total_live_rows = l1->num_rows;
      for (size_t c = 0; c < l1->columns.size(); ++c) {
        compacted->combined_type_masks[c] |= l1->columns[c]->type_mask;
        compacted->global_min_i64[c] = l1->columns[c]->min_i64;
        compacted->global_max_i64[c] = l1->columns[c]->max_i64;
      }
    }
    auto& index = live_rows_.at(tname);
    for (size_t r = 0; r < live_rowids.size(); ++r)
      index.at(live_rowids[r]) = Location{0, r};
    next->tables[tname] = compacted;
  }
  publish_locked(next);
  lk.unlock();
  epoch_mgr_.try_reclaim();
}

void LtapStore::invalidate_locked(uint64_t lsn) {
  auto next = std::make_shared<Manifest>();
  next->snapshot_lsn = std::max(lsn, manifest_->snapshot_lsn);
  next->schema_epoch = manifest_->schema_epoch + 1;
  live_rows_.clear();
  publish_locked(next);
}

void LtapStore::invalidate_all_tables() {
  {
    std::lock_guard<std::mutex> lk(manifest_mu_);
    invalidate_locked(manifest_->snapshot_lsn);
  }
  epoch_mgr_.try_reclaim();
}

std::shared_ptr<const Manifest> LtapStore::current_manifest() const {
  std::lock_guard<std::mutex> lk(manifest_mu_);
  return manifest_;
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
  // Bind on first read, allowing construction on a different thread.
  std::atomic<uint64_t> consumer{0};
  size_t seg_idx = 0;
  size_t row = 0;
  size_t delete_idx = 0;
  std::string last_err;
};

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
    bool safe = false;
    ValueType vt = st->snap->resolve_static_type(i, &safe);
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
  static std::atomic<uint64_t> next_consumer{1};
  thread_local const uint64_t me = next_consumer.fetch_add(1, std::memory_order_relaxed);
  auto owner = st->consumer.load(std::memory_order_relaxed);
  if (owner != me && (owner || !st->consumer.compare_exchange_strong(owner, me)))
    return EPERM;

  // A struct validity bit cannot hide a row from COUNT(*). Return a
  // zero-copy child slice for each consecutive run of visible rows.
  std::shared_ptr<const ColumnarSegment> seg;
  size_t start = 0, length = 0;
  while (!length) {
    if (st->seg_idx == st->snap->segments.size()) return 0;
    seg = st->snap->segments[st->seg_idx];
    const auto& hidden = st->snap->deleted_rowids->positions(st->seg_idx);
    while (st->delete_idx < hidden.size() && hidden[st->delete_idx] == st->row) {
      ++st->row;
      ++st->delete_idx;
    }
    start = st->row;
    st->row = st->delete_idx == hidden.size() ? seg->num_rows : hidden[st->delete_idx];
    length = st->row - start;
    if (st->row == seg->num_rows) {
      ++st->seg_idx;
      st->row = st->delete_idx = 0;
    }
  }
  const size_t ncols = seg->columns.size();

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
    ca->length = static_cast<int64_t>(length);
    ca->null_count = static_cast<int64_t>(col->null_count);
    ca->offset = static_cast<int64_t>(start);
    if (col->null_count && length != seg->num_rows) {
      ca->null_count = 0;
      for (size_t i = start; i < start + length; ++i)
        if (!(col->validity[i >> 3] & (1u << (i & 7)))) ++ca->null_count;
    }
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

  out->length = static_cast<int64_t>(length);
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
  auto m = current_manifest();
  return c_open_snapshot_stream(const_cast<Manifest*>(m.get()), table_name.c_str(),
                                snapshot_lsn, out_stream);
}

int LtapStore::c_open_snapshot_stream(void* ctx, const char* table_name,
                                       uint64_t snapshot_lsn, ArrowArrayStream* out_stream) {
  const auto* m = static_cast<const Manifest*>(ctx);
  if (!m || !table_name || !out_stream || snapshot_lsn != m->snapshot_lsn) return EINVAL;
  auto it = m->tables.find(table_name);
  if (it == m->tables.end()) return ENOENT;
  if (!it->second->arrow_layout_compatible()) return EINVAL;
  auto* st = new TableArrowStreamState();
  st->snap = it->second;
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
