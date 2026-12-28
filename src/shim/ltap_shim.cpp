#include "ltap_shim.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>

namespace ltap {

namespace {

std::string upper_trim(const std::string& s) {
  size_t i = 0;
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  std::string out = s.substr(i);
  for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return out;
}

// The system SQLite library may export preupdate support without declaring
// the optional API in its SDK headers. Resolve dynamically at runtime.
struct PreupdateApi {
  using Callback = void (*)(void*, sqlite3*, int, const char*, const char*,
                            sqlite3_int64, sqlite3_int64);
  using Hook = void* (*)(sqlite3*, Callback, void*);
  using Count = int (*)(sqlite3*);
  using Value = int (*)(sqlite3*, int, sqlite3_value**);
  Hook hook = reinterpret_cast<Hook>(dlsym(RTLD_DEFAULT, "sqlite3_preupdate_hook"));
  Count count = reinterpret_cast<Count>(dlsym(RTLD_DEFAULT, "sqlite3_preupdate_count"));
  Count blob = reinterpret_cast<Count>(dlsym(RTLD_DEFAULT, "sqlite3_preupdate_blobwrite"));
  Value value = reinterpret_cast<Value>(dlsym(RTLD_DEFAULT, "sqlite3_preupdate_new"));
};
const PreupdateApi preupdate;

RowValue copy_value(sqlite3_value* value) {
  switch (sqlite3_value_type(value)) {
    case SQLITE_INTEGER: return RowValue::make_int(sqlite3_value_int64(value));
    case SQLITE_FLOAT: return RowValue::make_double(sqlite3_value_double(value));
    case SQLITE_TEXT: {
      auto p = reinterpret_cast<const char*>(sqlite3_value_text(value));
      if (!p) throw std::bad_alloc();
      return RowValue::make_text(std::string(p, static_cast<size_t>(sqlite3_value_bytes(value))));
    }
    case SQLITE_BLOB: {
      auto p = static_cast<const char*>(sqlite3_value_blob(value));
      return RowValue::make_blob(
          std::string(p ? p : "", static_cast<size_t>(sqlite3_value_bytes(value))));
    }
    default: return RowValue::make_null();
  }
}

ValueType infer_declared_type(const char* decl) {
  if (!decl) return ValueType::kNull;
  std::string u = upper_trim(decl);
  if (u.find("INT") != std::string::npos) return ValueType::kInt64;
  if (u.find("CHAR") != std::string::npos || u.find("CLOB") != std::string::npos ||
      u.find("TEXT") != std::string::npos || u.find("DATE") != std::string::npos)
    return ValueType::kText;
  if (u.find("BLOB") != std::string::npos) return ValueType::kBlob;
  if (u.find("REAL") != std::string::npos || u.find("FLOA") != std::string::npos ||
      u.find("DOUB") != std::string::npos)
    return ValueType::kDouble;
  // NUMERIC / DECIMAL affinity can retain exact 64-bit integers; let observed types decide.
  return ValueType::kNull;
}

// The store contains main tables only. TEMP names belong to a connection
// and can change between prepare and step without changing the manifest.
void check_temp_schema(sqlite3* db, RouteResult& route) {
  if (route.decision != RouteDecision::kRouteToOlap || !db ||
      sqlite3_db_readonly(db, "temp") < 0) {
    return;
  }
  sqlite3_stmt* stmt = nullptr;
  const char* sql = "SELECT name FROM temp.sqlite_schema WHERE type IN ('table','view')";
  int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr);
  if (rc == SQLITE_OK) {
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
      const char* name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
      if (!name || std::any_of(route.referenced_tables.begin(), route.referenced_tables.end(),
                               [name](const auto& t) {
                                 return sqlite3_stricmp(name, t.c_str()) == 0;
                               })) {
        break;
      }
    }
  }
  sqlite3_finalize(stmt);
  if (rc != SQLITE_DONE) {
    route.decision = RouteDecision::kFallbackToSqlite;
    route.reason = FallbackReason::kTempSchema;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// LoadedPlugin (dlopen C-ABI)
// ---------------------------------------------------------------------------
LoadedPlugin::~LoadedPlugin() { unload(); }

bool LoadedPlugin::load(const std::string& dylib_path, const std::string& config_json,
                        std::string& err) {
  unload();
  dl_handle = dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl_handle) {
    const char* dl_err = dlerror();
    err = dl_err ? dl_err : "dlopen failed";
    return false;
  }
  auto init_fn = reinterpret_cast<sqlite_ltap_plugin_init_fn>(
      dlsym(dl_handle, "sqlite_ltap_plugin_init"));
  if (!init_fn) {
    err = "missing symbol sqlite_ltap_plugin_init";
    unload();
    return false;
  }
  int rc = init_fn(config_json.c_str(), &engine, &vtable);
  if (rc != 0 || !engine || !vtable.get_capabilities) {
    err = "sqlite_ltap_plugin_init returned error";
    unload();
    return false;
  }
  caps = vtable.get_capabilities(engine);
  if (caps.abi_version != SQLITE_LTAP_PLUGIN_ABI_VERSION) {
    err = "plugin ABI version mismatch";
    unload();
    return false;
  }
  return true;
}

void LoadedPlugin::unload() {
  if (engine && vtable.destroy_engine) {
    vtable.destroy_engine(engine);
  }
  engine = nullptr;
  vtable = {};
  caps = {};
  if (dl_handle) {
    dlclose(dl_handle);
    dl_handle = nullptr;
  }
}

// ---------------------------------------------------------------------------
// LtapStmt
// ---------------------------------------------------------------------------
LtapStmt::LtapStmt(LtapConnection& conn, std::string sql)
    : conn_(conn), sql_(std::move(sql)) {}

LtapStmt::~LtapStmt() {
  release_arrow_state();
  if (compiled_plan_ && conn_.plugin() && conn_.plugin()->vtable.destroy_plan) {
    conn_.plugin()->vtable.destroy_plan(conn_.plugin()->engine, compiled_plan_);
    compiled_plan_ = nullptr;
  }
  if (sqlite_stmt_) {
    sqlite3_finalize(sqlite_stmt_);
    sqlite_stmt_ = nullptr;
  }
}

void LtapStmt::release_arrow_state() {
  if (batch_active_ && cur_batch_.release) {
    cur_batch_.release(&cur_batch_);
  }
  batch_active_ = false;
  cur_row_in_batch_ = -1;
  if (schema_active_ && schema_.release) {
    schema_.release(&schema_);
  }
  schema_active_ = false;
  if (stream_active_ && stream_.release) {
    stream_.release(&stream_);
  }
  stream_active_ = false;
  active_snapshot_pin_.release();
  olap_executed_ = false;
}

int LtapStmt::prepare() {
  if (compiled_plan_ || sqlite_stmt_) return SQLITE_OK;
  uint64_t caps = conn_.plugin() ? conn_.plugin()->caps.capability_flags : 0;
  auto manifest = conn_.store().current_manifest();
  bool dirty = conn_.is_in_dirty_transaction();
  bool ext_writer = conn_.is_external_writer_detected();

  route_ = conn_.router().route(sql_, *manifest, dirty, ext_writer, caps);
  check_temp_schema(conn_.raw_db(), route_);
  // Guard 10 (Index-Aware Cost Guard): If SQLite's EXPLAIN QUERY PLAN uses a B-tree SEARCH
  // with zero SCAN nodes (point lookup, PK range, partial index seek, expression index seek,
  // or indexed MIN/MAX single-probe), stay on SQLite to guarantee 0 index regressions!
  if (route_.decision == RouteDecision::kRouteToOlap &&
      conn_.router().config().enable_eqp_index_guard && conn_.raw_db()) {
    std::string eqp_sql = "EXPLAIN QUERY PLAN " + sql_;
    sqlite3_stmt* eqp = nullptr;
    if (sqlite3_prepare_v2(conn_.raw_db(), eqp_sql.c_str(),
                           static_cast<int>(eqp_sql.size()), &eqp, nullptr) == SQLITE_OK) {
      bool has_search = false;
      bool has_scan = false;
      while (sqlite3_step(eqp) == SQLITE_ROW) {
        const char* detail = reinterpret_cast<const char*>(sqlite3_column_text(eqp, 3));
        if (!detail) continue;
        std::string d(detail);
        if (d.find("SEARCH ") != std::string::npos) has_search = true;
        if (d.find("SCAN ") != std::string::npos) has_scan = true;
      }
      sqlite3_finalize(eqp);
      if (has_search && !has_scan) {
        route_.decision = RouteDecision::kFallbackToSqlite;
        route_.reason = FallbackReason::kSqliteIndexFastPath;
      }
    }
  }
  if (route_.decision == RouteDecision::kRouteToOlap && conn_.plugin()) {
    char* err_msg = nullptr;
    int rc = -1;
    if (conn_.plugin()->vtable.compile_sql) {
      rc = conn_.plugin()->vtable.compile_sql(conn_.plugin()->engine,
                                              route_.normalized_sql.c_str(),
                                              &compiled_plan_, &err_msg);
    }
    if (rc == 0 && compiled_plan_) {
      is_olap_ = true;
      if (err_msg && conn_.plugin()->vtable.free_error)
        conn_.plugin()->vtable.free_error(conn_.plugin()->engine, err_msg);
      return SQLITE_OK;
    }
    if (err_msg && conn_.plugin()->vtable.free_error)
      conn_.plugin()->vtable.free_error(conn_.plugin()->engine, err_msg);
    // Fail-closed to stock SQLite if plugin cannot compile the query!
    route_.decision = RouteDecision::kFallbackToSqlite;
    route_.reason = FallbackReason::kBackendLacksCapability;
  }

  is_olap_ = false;
  return conn_.prepare_native(sql_.c_str(), &sqlite_stmt_, nullptr, effects_);
}

int LtapStmt::bind_int64(int idx, int64_t val) {
  auto it = prev_bind_types_.find(idx);
  if (it != prev_bind_types_.end() && it->second != ValueType::kInt64) bind_types_changed_ = true;
  auto cur = bindings_.find(idx);
  if (cur != bindings_.end() && cur->second.type != ValueType::kInt64) bind_types_changed_ = true;
  bindings_[idx] = RowValue::make_int(val);
  if (!is_olap_ && sqlite_stmt_) return sqlite3_bind_int64(sqlite_stmt_, idx, val);
  return SQLITE_OK;
}

int LtapStmt::bind_double(int idx, double val) {
  auto it = prev_bind_types_.find(idx);
  if (it != prev_bind_types_.end() && it->second != ValueType::kDouble) bind_types_changed_ = true;
  auto cur = bindings_.find(idx);
  if (cur != bindings_.end() && cur->second.type != ValueType::kDouble) bind_types_changed_ = true;
  bindings_[idx] = RowValue::make_double(val);
  if (!is_olap_ && sqlite_stmt_) return sqlite3_bind_double(sqlite_stmt_, idx, val);
  return SQLITE_OK;
}

int LtapStmt::bind_text(int idx, const std::string& val) {
  auto it = prev_bind_types_.find(idx);
  if (it != prev_bind_types_.end() && it->second != ValueType::kText) bind_types_changed_ = true;
  auto cur = bindings_.find(idx);
  if (cur != bindings_.end() && cur->second.type != ValueType::kText) bind_types_changed_ = true;
  bindings_[idx] = RowValue::make_text(val);
  if (!is_olap_ && sqlite_stmt_)
    return sqlite3_bind_text(sqlite_stmt_, idx, val.c_str(), static_cast<int>(val.size()),
                             SQLITE_TRANSIENT);
  return SQLITE_OK;
}

int LtapStmt::bind_null(int idx) {
  auto it = prev_bind_types_.find(idx);
  if (it != prev_bind_types_.end() && it->second != ValueType::kNull) bind_types_changed_ = true;
  auto cur = bindings_.find(idx);
  if (cur != bindings_.end() && cur->second.type != ValueType::kNull) bind_types_changed_ = true;
  bindings_[idx] = RowValue::make_null();
  if (!is_olap_ && sqlite_stmt_) return sqlite3_bind_null(sqlite_stmt_, idx);
  return SQLITE_OK;
}

int LtapStmt::execute_olap() {
  // Strict RYOW mode waits until applier catches up to both this connection's commits
  // and any commits enqueued on the shared LtapStore by peer connections.
  uint64_t target = std::max(conn_.last_committed_lsn(), conn_.store().latest_enqueued_lsn());
  if (conn_.router().config().strict_ryow && target > 0) {
    conn_.store().wait_for_lsn(target, 5000);
  }

  EpochManager::ReadGuard ebr_guard(conn_.store().epoch_manager());
  active_snapshot_pin_ = conn_.store().pin_current_snapshot();
  const auto& manifest = active_snapshot_pin_.manifest();

  // Re-validate routing at execute time: a commit, DDL, or TEMP table can occur between
  // prepare() and step() (or across reset() reuse).
  const bool caught_up = manifest->snapshot_lsn >= conn_.last_committed_lsn();
  auto current = conn_.router().route(sql_, *manifest, conn_.is_in_dirty_transaction(),
                                      conn_.is_external_writer_detected(),
                                      conn_.plugin() ? conn_.plugin()->caps.capability_flags : 0);
  check_temp_schema(conn_.raw_db(), current);
  if (bind_types_changed_ || !caught_up || current.decision != RouteDecision::kRouteToOlap) {
    active_snapshot_pin_.release();
    is_olap_ = false;
    route_.decision = RouteDecision::kFallbackToSqlite;
    route_.reason = bind_types_changed_ ? FallbackReason::kBindTypeDrift
                  : !caught_up          ? FallbackReason::kStaleSnapshot
                                        : current.reason;
    int rc = conn_.prepare_native(sql_.c_str(), &sqlite_stmt_, nullptr, effects_);
    if (rc != SQLITE_OK) return rc;
    for (const auto& [idx, v] : bindings_) {
      if (v.type == ValueType::kInt64) sqlite3_bind_int64(sqlite_stmt_, idx, v.i64);
      else if (v.type == ValueType::kDouble) sqlite3_bind_double(sqlite_stmt_, idx, v.f64);
      else if (v.type == ValueType::kText)
        sqlite3_bind_text(sqlite_stmt_, idx, v.str.c_str(), static_cast<int>(v.str.size()),
                          SQLITE_TRANSIENT);
      else sqlite3_bind_null(sqlite_stmt_, idx);
    }
    return SQLITE_OK;
  }

  for (const auto& [idx, v] : bindings_) prev_bind_types_[idx] = v.type;

  SnapshotToken snap{};
  snap.snapshot_lsn = manifest->snapshot_lsn;
  snap.wal_mx_frame = manifest->wal_mx_frame;
  snap.wal_salt1 = manifest->wal_salt1;
  snap.wal_salt2 = manifest->wal_salt2;
  snap.table_provider_ctx = &conn_.store();
  snap.open_table_stream = &LtapStore::c_open_table_stream;

  char* err_msg = nullptr;
  conn_.register_active_stmt(this);
  int rc = conn_.plugin()->vtable.execute(conn_.plugin()->engine, compiled_plan_,
                                          &snap, &stream_, &err_msg);
  conn_.unregister_active_stmt(this);
  if (rc != 0) {
    active_snapshot_pin_.release();
    if (err_msg) {
      fprintf(stderr, "[ltap_shim] plugin execute error: %s\n", err_msg);
      if (conn_.plugin()->vtable.free_error)
        conn_.plugin()->vtable.free_error(conn_.plugin()->engine, err_msg);
    }
    return SQLITE_ERROR;
  }
  stream_active_ = true;
  if (stream_.get_schema(&stream_, &schema_) != 0) {
    release_arrow_state();
    return SQLITE_ERROR;
  }
  schema_active_ = true;
  text_scratch_.resize(static_cast<size_t>(schema_.n_children));
  olap_executed_ = true;
  return SQLITE_OK;
}

int LtapStmt::step() {
  if (!is_olap_) return conn_.step_native(sqlite_stmt_, effects_);

  if (exhausted_) return SQLITE_DONE;
  if (!olap_executed_) {
    int rc = execute_olap();
    if (rc != SQLITE_OK) {
      release_arrow_state();
      return rc;
    }
    if (!is_olap_) return conn_.step_native(sqlite_stmt_, effects_);
  }

  while (true) {
    if (batch_active_ && cur_row_in_batch_ + 1 < cur_batch_.length) {
      ++cur_row_in_batch_;
      return SQLITE_ROW;
    }
    if (batch_active_ && cur_batch_.release) {
      cur_batch_.release(&cur_batch_);
    }
    batch_active_ = false;
    cur_row_in_batch_ = -1;
    std::memset(&cur_batch_, 0, sizeof(cur_batch_));
    if (stream_.get_next(&stream_, &cur_batch_) != 0) {
      release_arrow_state();
      return SQLITE_ERROR;
    }
    if (!cur_batch_.release) {
      release_arrow_state();
      exhausted_ = true;
      return SQLITE_DONE;
    }
    batch_active_ = true;
    if (cur_batch_.length > 0) {
      cur_row_in_batch_ = 0;
      return SQLITE_ROW;
    }
  }
}

int LtapStmt::reset() {
  if (!is_olap_) {
    return sqlite_stmt_ ? sqlite3_reset(sqlite_stmt_) : SQLITE_OK;
  }
  release_arrow_state();
  exhausted_ = false;
  bind_types_changed_ = false;
  return SQLITE_OK;
}

void LtapStmt::cancel() {
  if (is_olap_ && compiled_plan_ && conn_.plugin() && conn_.plugin()->vtable.cancel) {
    conn_.plugin()->vtable.cancel(conn_.plugin()->engine, compiled_plan_);
  }
}

int LtapStmt::column_count() const {
  if (!is_olap_) return sqlite_stmt_ ? sqlite3_column_count(sqlite_stmt_) : 0;
  return schema_active_ ? static_cast<int>(schema_.n_children) : 0;
}

int LtapStmt::column_type(int col) const {
  if (!is_olap_) return sqlite_stmt_ ? sqlite3_column_type(sqlite_stmt_, col) : SQLITE_NULL;
  if (!batch_active_ || col < 0 || col >= cur_batch_.n_children) return SQLITE_NULL;
  const ArrowArray* child = cur_batch_.children[col];
  int64_t r = cur_row_in_batch_ + child->offset;
  if (child->buffers[0]) {
    const auto* bm = static_cast<const uint8_t*>(child->buffers[0]);
    if (((bm[r >> 3] >> (r & 7)) & 1u) == 0) return SQLITE_NULL;
  }
  const char* fmt = schema_.children[col]->format;
  if (!fmt) return SQLITE_NULL;
  if (fmt[0] == 'l' || fmt[0] == 'i' || fmt[0] == 's' || fmt[0] == 'c' || fmt[0] == 'L')
    return SQLITE_INTEGER;
  if (fmt[0] == 'g' || fmt[0] == 'f' || fmt[0] == 'd') return SQLITE_FLOAT;
  if (fmt[0] == 'u' || fmt[0] == 'U') return SQLITE_TEXT;
  if (fmt[0] == 'z' || fmt[0] == 'Z') return SQLITE_BLOB;
  return SQLITE_TEXT;
}

int64_t LtapStmt::column_int64(int col) const {
  if (!is_olap_) return sqlite_stmt_ ? sqlite3_column_int64(sqlite_stmt_, col) : 0;
  if (column_type(col) == SQLITE_NULL) return 0;
  const ArrowArray* child = cur_batch_.children[col];
  int64_t r = cur_row_in_batch_ + child->offset;
  const char* fmt = schema_.children[col]->format;
  if (fmt[0] == 'l') return static_cast<const int64_t*>(child->buffers[1])[r];
  if (fmt[0] == 'i') return static_cast<const int32_t*>(child->buffers[1])[r];
  if (fmt[0] == 'g') return static_cast<int64_t>(static_cast<const double*>(child->buffers[1])[r]);
  return 0;
}

double LtapStmt::column_double(int col) const {
  if (!is_olap_) return sqlite_stmt_ ? sqlite3_column_double(sqlite_stmt_, col) : 0.0;
  if (column_type(col) == SQLITE_NULL) return 0.0;
  const ArrowArray* child = cur_batch_.children[col];
  int64_t r = cur_row_in_batch_ + child->offset;
  const char* fmt = schema_.children[col]->format;
  if (fmt[0] == 'g') {
    double v = static_cast<const double*>(child->buffers[1])[r];
    return std::isnan(v) ? 0.0 : v;
  }
  if (fmt[0] == 'f') return static_cast<const float*>(child->buffers[1])[r];
  if (fmt[0] == 'l') return static_cast<double>(static_cast<const int64_t*>(child->buffers[1])[r]);
  return 0.0;
}

const unsigned char* LtapStmt::column_text(int col) {
  if (!is_olap_) return sqlite_stmt_ ? sqlite3_column_text(sqlite_stmt_, col) : nullptr;
  if (column_type(col) == SQLITE_NULL) return nullptr;
  const ArrowArray* child = cur_batch_.children[col];
  int64_t r = cur_row_in_batch_ + child->offset;
  const char* fmt = schema_.children[col]->format;
  std::string& slot = text_scratch_[static_cast<size_t>(col)];
  if (fmt[0] == 'u' || fmt[0] == 'z') {
    const auto* offs = static_cast<const int32_t*>(child->buffers[1]);
    const auto* data = static_cast<const char*>(child->buffers[2]);
    slot.assign(data + offs[r], static_cast<size_t>(offs[r + 1] - offs[r]));
  } else if (fmt[0] == 'U' || fmt[0] == 'Z') {
    const auto* offs = static_cast<const int64_t*>(child->buffers[1]);
    const auto* data = static_cast<const char*>(child->buffers[2]);
    slot.assign(data + offs[r], static_cast<size_t>(offs[r + 1] - offs[r]));
  } else if (fmt[0] == 'l' || fmt[0] == 'i') {
    slot = std::to_string(column_int64(col));
  } else {
    slot = std::to_string(column_double(col));
  }
  // std::string::c_str() guarantees NUL-termination for Saboteur #9!
  return reinterpret_cast<const unsigned char*>(slot.c_str());
}

int LtapStmt::column_bytes(int col) {
  if (!is_olap_) return sqlite_stmt_ ? sqlite3_column_bytes(sqlite_stmt_, col) : 0;
  if (!column_text(col)) return 0;
  return static_cast<int>(text_scratch_[static_cast<size_t>(col)].size());
}

// ---------------------------------------------------------------------------
// LtapConnection
// ---------------------------------------------------------------------------
LtapConnection::LtapConnection(const std::string& db_path,
                               std::shared_ptr<LtapStore> store,
                               RouterConfig router_cfg)
    : db_path_(db_path), store_(std::move(store)), router_(router_cfg) {}

LtapConnection::~LtapConnection() { close(); }

int LtapConnection::on_wal_commit(void* ctx, sqlite3* /*db*/, const char* db_name,
                                  int n_pages) {
  auto* self = static_cast<LtapConnection*>(ctx);
  if (!self) return SQLITE_OK;
  if (db_name && std::strcmp(db_name, "main") != 0) return SQLITE_OK;
  // SQLite has already committed. Uncertain capture must invalidate OLAP,
  // never cause a partial replay or turn a successful commit into a retry.
  if (!self->capture_enabled_ || self->capture_failed_) {
    self->store_->invalidate_all_tables();
    self->txn_buf_.clear();
    self->capture_failed_ = false;
    return SQLITE_OK;
  }
  // Saboteur #2: Publish staged deltas strictly post-WAL-append!
  if (!self->txn_buf_.staged.empty()) {
    CommittedBatch batch;
    batch.wal_mx_frame = static_cast<uint64_t>(n_pages);
    batch.deltas = std::move(self->txn_buf_.staged);
    uint64_t lsn = self->store_->enqueue_committed_batch(std::move(batch));
    self->last_committed_lsn_.store(lsn, std::memory_order_release);
  }
  self->txn_buf_.clear();
  return SQLITE_OK;
}

void LtapConnection::on_rollback(void* ctx) {
  auto* self = static_cast<LtapConnection*>(ctx);
  if (self) {
    self->txn_buf_.clear();
    self->capture_failed_ = false;
  }
}

int LtapConnection::open() {
  int rc = sqlite3_open(db_path_.c_str(), &db_);
  if (rc != SQLITE_OK) return rc;

  sqlite3_exec(db_, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;", nullptr, nullptr, nullptr);
  // Saboteur #5: Disable auto-checkpoint so un-applied WAL frames are never truncated!
  sqlite3_wal_autocheckpoint(db_, 0);
  sqlite3_set_authorizer(db_, &LtapConnection::authorize, this);
  capture_enabled_ = preupdate.hook && preupdate.count && preupdate.value && preupdate.blob;
  if (capture_enabled_) preupdate.hook(db_, &LtapConnection::on_preupdate, this);
  sqlite3_wal_hook(db_, &LtapConnection::on_wal_commit, this);
  sqlite3_rollback_hook(db_, &LtapConnection::on_rollback, this);

  // Record initial data_version to detect external multi-process writers (Saboteur #3)
  sqlite3_stmt* st = nullptr;
  if (sqlite3_prepare_v2(db_, "PRAGMA data_version;", -1, &st, nullptr) == SQLITE_OK) {
    if (sqlite3_step(st) == SQLITE_ROW) last_data_version_ = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
  }
  return SQLITE_OK;
}

void LtapConnection::close() {
  plugin_.reset();
  if (db_) {
    sqlite3_close(db_);
    db_ = nullptr;
  }
}

bool LtapConnection::load_plugin(const std::string& dylib_path,
                                 const std::string& config_json,
                                 std::string& err) {
  auto p = std::make_unique<LoadedPlugin>();
  if (!p->load(dylib_path, config_json, err)) return false;
  plugin_ = std::move(p);
  return true;
}

int LtapConnection::authorize(void* ctx, int op, const char* first, const char* second,
                              const char*, const char*) {
  auto& self = *static_cast<LtapConnection*>(ctx);
  auto* effects = self.preparing_;
  if (!effects) return SQLITE_OK;
  if (op == SQLITE_SAVEPOINT) {
    effects->savepoint_op = first ? first : "";
    effects->name = second ? second : "";
  } else if (op == SQLITE_ALTER_TABLE || op == SQLITE_DROP_TABLE ||
             op == SQLITE_DROP_VTABLE || op == SQLITE_ATTACH || op == SQLITE_DETACH) {
    effects->invalidate = true;
  }
  return SQLITE_OK;
}

int LtapConnection::prepare_native(const char* sql, sqlite3_stmt** stmt, const char** tail,
                                   StatementEffects& effects) {
  effects = {};
  preparing_ = &effects;
  int rc = sqlite3_prepare_v2(db_, sql, -1, stmt, tail);
  preparing_ = nullptr;
  return rc;
}

void LtapConnection::on_preupdate(void* ctx, sqlite3* db, int op, const char* schema,
                                  const char* name, sqlite3_int64 before, sqlite3_int64 after) {
  auto& self = *static_cast<LtapConnection*>(ctx);
  if (self.capture_failed_ || !schema || std::strcmp(schema, "main") != 0 || !name) return;
  try {
    std::string table(name);
    for (char& c : table) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    auto m = self.store_->current_manifest();
    auto it = m->tables.find(table);
    if (it == m->tables.end()) return;
    const auto& ts = it->second->schema;
    if (ts.without_rowid || ts.has_custom_collation) return;
    if (!self.stepping_ || ts.has_generated_columns || preupdate.blob(db) >= 0 ||
        preupdate.count(db) != static_cast<int>(ts.columns.size())) {
      self.capture_failed_ = true;
      return;
    }
    RowDelta d;
    d.table_name = std::move(table);
    d.op = op == SQLITE_INSERT ? DeltaOp::kInsert
         : op == SQLITE_DELETE ? DeltaOp::kDelete
                               : DeltaOp::kUpdate;
    if (op != SQLITE_INSERT) d.old_rowid = before;
    if (op != SQLITE_DELETE) {
      d.new_rowid = after;
      for (int i = 0; i < preupdate.count(db); ++i) {
        sqlite3_value* v = nullptr;
        if (preupdate.value(db, i, &v) != SQLITE_OK || !v) {
          self.capture_failed_ = true;
          return;
        }
        // SQLite may store integral REAL values as integers on disk.
        if (ts.columns[i].declared_type == ValueType::kDouble &&
            sqlite3_value_type(v) == SQLITE_INTEGER) {
          d.new_values.push_back(RowValue::make_double(sqlite3_value_double(v)));
        } else {
          d.new_values.push_back(copy_value(v));
        }
      }
    }
    self.txn_buf_.push_delta(std::move(d));
  } catch (...) {
    self.capture_failed_ = true;
  }
}

int LtapConnection::step_native(sqlite3_stmt* stmt, const StatementEffects& effects) {
  if (!stmt) return SQLITE_MISUSE;
  if (!sqlite3_stmt_busy(stmt)) {
    txn_buf_.begin_statement();
    changes_before_ = sqlite3_total_changes64(db_);
  }
  if (!capture_enabled_ && !sqlite3_stmt_readonly(stmt)) capture_failed_ = true;
  stepping_ = true;
  int rc = sqlite3_step(stmt);
  stepping_ = false;
  if (rc == SQLITE_ROW) return rc;
  if (rc != SQLITE_DONE) {
    // OR FAIL can preserve a prefix of a failed statement. Avoid guessing
    // which images survived when SQLite reports partially applied changes.
    if (!sqlite3_stmt_readonly(stmt) &&
        (sqlite3_changes(db_) || sqlite3_total_changes64(db_) != changes_before_)) {
      capture_failed_ = true;
      if (sqlite3_get_autocommit(db_)) {
        store_->invalidate_all_tables();
        capture_failed_ = false;
      }
    }
    txn_buf_.rollback_current_statement();
    return rc;
  }
  if (effects.savepoint_op == "BEGIN") txn_buf_.push_savepoint(effects.name);
  if (effects.savepoint_op == "RELEASE") txn_buf_.release_savepoint(effects.name);
  if (effects.savepoint_op == "ROLLBACK") txn_buf_.rollback_to_savepoint(effects.name);
  // In-memory and non-WAL databases do not fire sqlite3_wal_hook.
  if (sqlite3_get_autocommit(db_) && (txn_buf_.has_uncommitted_writes || capture_failed_)) {
    store_->invalidate_all_tables();
    txn_buf_.clear();
    capture_failed_ = false;
  }
  if (effects.invalidate || upper_trim(sqlite3_sql(stmt)).rfind("VACUUM", 0) == 0) {
    store_->invalidate_all_tables();
  }
  return rc;
}

int LtapConnection::exec(const std::string& sql, std::string* err_out) {
  auto t0 = std::chrono::steady_clock::now();
  const char* tail = sql.c_str();
  int rc = SQLITE_OK;
  while (*tail) {
    sqlite3_stmt* stmt = nullptr;
    StatementEffects effects;
    rc = prepare_native(tail, &stmt, &tail, effects);
    if (rc != SQLITE_OK) break;
    if (!stmt) continue;
    do {
      rc = step_native(stmt, effects);
    } while (rc == SQLITE_ROW);
    const int finish = sqlite3_finalize(stmt);
    if (rc != SQLITE_DONE) break;
    rc = finish;
    if (rc != SQLITE_OK) break;
  }
  if (rc == SQLITE_OK) {
    auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    store_->record_oltp_latency_us(static_cast<uint64_t>(dt_us));
  } else if (err_out) {
    *err_out = sqlite3_errmsg(db_);
  }
  return rc;
}

std::unique_ptr<LtapStmt> LtapConnection::prepare(const std::string& sql) {
  auto st = std::make_unique<LtapStmt>(*this, sql);
  st->prepare();
  return st;
}

int LtapConnection::sync_existing_tables() {
  if (is_in_dirty_transaction() || !store_->wait_for_lsn(last_committed_lsn(), 5000)) {
    return SQLITE_BUSY;
  }
  sqlite3_stmt* st = nullptr;
  // Use SQLite's schema metadata, including quoted names and nonstandard whitespace.
  const char* q = "SELECT m.name, m.sql, t.wr, t.strict FROM main.sqlite_schema m "
                  "JOIN pragma_table_list t ON t.name=m.name AND t.schema='main' "
                  "WHERE t.type='table' AND m.type='table' AND m.name NOT GLOB 'sqlite_*'";
  if (sqlite3_prepare_v2(db_, q, -1, &st, nullptr) != SQLITE_OK) return SQLITE_ERROR;

  struct TInfo {
    std::string name;
    std::string ddl;
    bool without_rowid;
    bool strict;
  };
  std::vector<TInfo> tables;
  int rc = SQLITE_OK;
  while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
    const char* n = reinterpret_cast<const char*>(sqlite3_column_text(st, 0));
    const char* d = reinterpret_cast<const char*>(sqlite3_column_text(st, 1));
    if (n) {
      tables.push_back(TInfo{n, d ? d : "", sqlite3_column_int(st, 2) != 0,
                             sqlite3_column_int(st, 3) != 0});
    }
  }
  sqlite3_finalize(st);
  if (rc != SQLITE_DONE) return rc;

  auto quote = [](const std::string& name) {
    std::string result = "\"";
    for (char c : name) {
      if (c == '"') result += '"';
      result += c;
    }
    return result + '"';
  };

  for (const auto& ti : tables) {
    std::string ddl_u = upper_trim(ti.ddl);
    TableSchema schema;
    schema.name = ti.name;
    for (char& c : schema.name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    schema.without_rowid = ti.without_rowid;
    schema.is_strict = ti.strict;
    schema.has_custom_collation = (ddl_u.find("COLLATE NOCASE") != std::string::npos ||
                                   ddl_u.find("COLLATE RTRIM") != std::string::npos);

    // Use PRAGMA main.table_xinfo to include normal (hidden=0) and VIRTUAL/STORED generated (hidden=2,3) columns
    std::string pragma = "PRAGMA main.table_xinfo(" + quote(ti.name) + ");";
    std::vector<std::string> raw_col_names;
    sqlite3_stmt* cst = nullptr;
    if (sqlite3_prepare_v2(db_, pragma.c_str(), -1, &cst, nullptr) == SQLITE_OK) {
      while ((rc = sqlite3_step(cst)) == SQLITE_ROW) {
        int hidden = sqlite3_column_int(cst, 6);
        if (hidden == 2 || hidden == 3) schema.has_generated_columns = true;
        if (hidden == 1) continue;  // skip internal hidden virtual-table columns
        const char* raw_nm = reinterpret_cast<const char*>(sqlite3_column_text(cst, 1));
        if (!raw_nm) continue;
        raw_col_names.emplace_back(raw_nm);
        ColumnSchema cs;
        cs.name = raw_nm;
        for (char& c : cs.name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        cs.declared_type = infer_declared_type(
            reinterpret_cast<const char*>(sqlite3_column_text(cst, 2)));
        cs.is_strict = schema.is_strict;
        schema.columns.push_back(std::move(cs));
      }
      sqlite3_finalize(cst);
      if (rc != SQLITE_DONE) return rc;
    } else {
      return SQLITE_ERROR;
    }

    // An explicit column can shadow any of SQLite's three rowid aliases.
    std::string identity;
    for (auto alias : {"rowid", "_rowid_", "oid"}) {
      if (std::none_of(schema.columns.begin(), schema.columns.end(),
                       [&](const ColumnSchema& c) { return c.name == alias; })) {
        identity = alias;
        break;
      }
    }
    if (identity.empty()) schema.without_rowid = true;

    store_->register_table(schema);
    if (schema.without_rowid || schema.has_custom_collation || raw_col_names.empty()) continue;

    // Zero-ETL initial snapshot load into Plane 1 L1 BitPacked segments
    std::string sel = "SELECT " + identity;
    for (const auto& col_name : raw_col_names) sel += ", " + quote(col_name);
    sel += " FROM main." + quote(ti.name) + ";";
    sqlite3_stmt* rst = nullptr;
    if (sqlite3_prepare_v2(db_, sel.c_str(), -1, &rst, nullptr) == SQLITE_OK) {
      std::vector<int64_t> rowids;
      std::vector<std::vector<RowValue>> rows;
      int ncols = static_cast<int>(schema.columns.size());
      while ((rc = sqlite3_step(rst)) == SQLITE_ROW) {
        rowids.push_back(sqlite3_column_int64(rst, 0));
        std::vector<RowValue> row(static_cast<size_t>(ncols));
        for (int c = 0; c < ncols; ++c) {
          int t = sqlite3_column_type(rst, c + 1);
          if (t == SQLITE_NULL) row[c] = RowValue::make_null();
          else if (t == SQLITE_INTEGER) row[c] = RowValue::make_int(sqlite3_column_int64(rst, c + 1));
          else if (t == SQLITE_FLOAT) row[c] = RowValue::make_double(sqlite3_column_double(rst, c + 1));
          else if (t == SQLITE_TEXT) {
            const char* p = reinterpret_cast<const char*>(sqlite3_column_text(rst, c + 1));
            int len = sqlite3_column_bytes(rst, c + 1);
            row[c] = RowValue::make_text(std::string(p ? p : "", static_cast<size_t>(len)));
          } else {
            const char* p = static_cast<const char*>(sqlite3_column_blob(rst, c + 1));
            int len = sqlite3_column_bytes(rst, c + 1);
            row[c] = RowValue::make_blob(std::string(p ? p : "", static_cast<size_t>(len)));
          }
        }
        rows.push_back(std::move(row));
      }
      sqlite3_finalize(rst);
      if (rc != SQLITE_DONE) return rc;
      if (!rows.empty()) {
        store_->ingest_initial_rows(schema.name, rowids, rows, 1);
      }
    } else {
      return SQLITE_ERROR;
    }
  }
  return SQLITE_OK;
}

int LtapConnection::checkpoint_bounded() {
  // Only checkpoint once Plane 1 has durably applied the latest committed LSN!
  if (store_->applied_lsn() < last_committed_lsn()) return SQLITE_BUSY;
  int log_frames = 0, ckpt_frames = 0;
  int rc = sqlite3_wal_checkpoint_v2(db_, nullptr, SQLITE_CHECKPOINT_PASSIVE,
                                     &log_frames, &ckpt_frames);
  if (rc == SQLITE_OK) store_->mark_durable_lsn(store_->applied_lsn());
  return rc;
}

void LtapConnection::interrupt() {
  if (db_) sqlite3_interrupt(db_);
  LtapStmt* s = active_stmt_.load(std::memory_order_acquire);
  if (s) s->cancel();
}

bool LtapConnection::is_external_writer_detected() {
  if (!db_) return false;
  sqlite3_stmt* st = nullptr;
  int64_t dv = last_data_version_;
  if (sqlite3_prepare_v2(db_, "PRAGMA data_version;", -1, &st, nullptr) == SQLITE_OK) {
    if (sqlite3_step(st) == SQLITE_ROW) dv = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
  }
  return dv != last_data_version_;
}

bool LtapConnection::is_in_dirty_transaction() const {
  if (!db_) return false;
  return capture_failed_ || (sqlite3_get_autocommit(db_) == 0) || txn_buf_.has_uncommitted_writes;
}

// The store contains main tables only. TEMP names belong to a connection
// and can change between prepare and step without changing the manifest.
void check_temp_schema(sqlite3* db, RouteResult& route) {
  if (route.decision != RouteDecision::kRouteToOlap || !db ||
      sqlite3_db_readonly(db, "temp") < 0) {
    return;
  }
  sqlite3_stmt* stmt = nullptr;
  const char* sql = "SELECT name FROM temp.sqlite_schema WHERE type IN ('table','view')";
  int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr);
  if (rc == SQLITE_OK) {
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
      const char* name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
      if (!name || std::any_of(route.referenced_tables.begin(), route.referenced_tables.end(),
                               [name](const auto& t) {
                                 return sqlite3_stricmp(name, t.c_str()) == 0;
                               })) {
        break;
      }
    }
  }
  sqlite3_finalize(stmt);
  if (rc != SQLITE_DONE) {
    route.decision = RouteDecision::kFallbackToSqlite;
    route.reason = FallbackReason::kTempSchema;
  }
}

}  // namespace ltap
