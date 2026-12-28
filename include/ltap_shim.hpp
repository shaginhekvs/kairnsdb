#pragma once
#include <sqlite3.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "arrow_c_data.h"
#include "ltap_router.hpp"
#include "ltap_storage.hpp"
#include "sqlite_olap_plugin.h"

namespace ltap {

struct LoadedPlugin {
  void* dl_handle = nullptr;
  void* engine = nullptr;
  OlapEngineVTable vtable{};
  OlapCapabilities caps{};

  ~LoadedPlugin();
  bool load(const std::string& dylib_path, const std::string& config_json, std::string& err);
  void unload();
};

// Savepoint-safe staging arena for a single SQLite connection (resolves Saboteur #1 & #2).
struct TxnDeltaBuffer {
  struct SavepointMark {
    std::string name;
    size_t delta_index = 0;
  };
  std::vector<RowDelta> staged;
  std::vector<SavepointMark> savepoints;
  uint64_t cur_stmt_seq = 0;
  bool has_uncommitted_writes = false;

  void begin_statement() { ++cur_stmt_seq; }
  void push_delta(RowDelta d) {
    d.stmt_seq = cur_stmt_seq;
    staged.push_back(std::move(d));
    has_uncommitted_writes = true;
  }
  void rollback_current_statement() {
    while (!staged.empty() && staged.back().stmt_seq == cur_stmt_seq) {
      staged.pop_back();
    }
    has_uncommitted_writes = !staged.empty();
  }
  void push_savepoint(const std::string& name) {
    savepoints.push_back(SavepointMark{name, staged.size()});
  }
  void release_savepoint(const std::string& name) {
    for (auto it = savepoints.rbegin(); it != savepoints.rend(); ++it) {
      if (sqlite3_stricmp(it->name.c_str(), name.c_str()) == 0) {
        savepoints.erase(std::next(it).base(), savepoints.end());
        return;
      }
    }
  }
  void rollback_to_savepoint(const std::string& name) {
    for (auto it = savepoints.rbegin(); it != savepoints.rend(); ++it) {
      if (sqlite3_stricmp(it->name.c_str(), name.c_str()) == 0) {
        staged.resize(it->delta_index);
        savepoints.erase(it.base(), savepoints.end());
        has_uncommitted_writes = !staged.empty();
        return;
      }
    }
  }
  void clear() {
    staged.clear();
    savepoints.clear();
    has_uncommitted_writes = false;
  }
};

// SQLite supplies decoded savepoint names at prepare time. Apply them only
// once the statement actually succeeds, including on prepared-statement reuse.
struct StatementEffects {
  std::string savepoint_op, name;
  bool invalidate = false;
};

class LtapConnection;

// Shimmed sqlite3_stmt supporting transparent fallback to SQLite OR zero-copy ArrowArrayStream
// from any OlapEngineVTable plugin, with NUL-terminated scratch arena & bind-type-drift checks.
class LtapStmt {
 public:
  LtapStmt(LtapConnection& conn, std::string sql);
  ~LtapStmt();

  int prepare();
  int bind_int64(int idx, int64_t val);
  int bind_double(int idx, double val);
  int bind_text(int idx, const std::string& val);
  int bind_null(int idx);

  int step();
  int reset();
  void cancel();

  int column_count() const;
  int column_type(int col) const;
  int64_t column_int64(int col) const;
  double column_double(int col) const;
  const unsigned char* column_text(int col);
  int column_bytes(int col);

  bool routed_to_olap() const { return is_olap_; }
  FallbackReason fallback_reason() const { return route_.reason; }

 private:
  int execute_olap();
  void release_arrow_state();
  int materialize_row_from_batch(int64_t row_idx);

  LtapConnection& conn_;
  std::string sql_;
  RouteResult route_;
  bool is_olap_ = false;
  bool olap_executed_ = false;
  bool exhausted_ = false;
  bool bind_types_changed_ = false;

  sqlite3_stmt* sqlite_stmt_ = nullptr;
  StatementEffects effects_;
  std::unordered_map<int, RowValue> bindings_;
  std::unordered_map<int, ValueType> prev_bind_types_;

  // Plane 2 execution handles
  void* compiled_plan_ = nullptr;
  std::shared_ptr<const Manifest> pinned_manifest_;
  SnapshotToken snapshot_{};
  ArrowArrayStream stream_{};
  bool stream_active_ = false;
  ArrowSchema schema_{};
  bool schema_active_ = false;
  ArrowArray cur_batch_{};
  bool batch_active_ = false;
  int64_t cur_row_in_batch_ = -1;

  // Statement-owned NUL-terminated scratch arena for Arrow UTF-8/BLOB slices (Saboteur #9)
  std::vector<std::string> text_scratch_;
};

// Shimmed sqlite3* connection integrating Plane 1 LtapStore + Plane 2 LoadedPlugin.
class LtapConnection {
 public:
  LtapConnection(const std::string& db_path,
                 std::shared_ptr<LtapStore> store,
                 RouterConfig router_cfg = {});
  ~LtapConnection();

  int open();
  void close();

  bool load_plugin(const std::string& dylib_path, const std::string& config_json, std::string& err);
  int exec(const std::string& sql, std::string* err_out = nullptr);
  std::unique_ptr<LtapStmt> prepare(const std::string& sql);

  // Syncs initial SQLite tables into Plane 1 LtapStore (zero-ETL initial snapshot).
  int sync_existing_tables();

  // Drives bounded PASSIVE WAL checkpoint strictly up to durable_lsn (Saboteur #5).
  int checkpoint_bounded();

  // Cooperative interrupt: cancels both SQLite and active OLAP plugin plan (Saboteur #9).
  void interrupt();

  bool is_external_writer_detected();
  bool is_in_dirty_transaction() const;

  sqlite3* raw_db() const { return db_; }
  LtapStore& store() { return *store_; }
  const QueryRouter& router() const { return router_; }
  LoadedPlugin* plugin() { return plugin_.get(); }
  TxnDeltaBuffer& txn_buf() { return txn_buf_; }
  uint64_t last_committed_lsn() const { return last_committed_lsn_.load(std::memory_order_acquire); }

  void register_active_stmt(LtapStmt* s) { active_stmt_.store(s, std::memory_order_release); }
  void unregister_active_stmt(LtapStmt* s) {
    LtapStmt* expected = s;
    active_stmt_.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
  }

 private:
  friend class LtapStmt;
  int prepare_native(const char* sql, sqlite3_stmt** stmt, const char** tail, StatementEffects& effects);
  int step_native(sqlite3_stmt* stmt, const StatementEffects& effects);
  static int authorize(void*, int, const char*, const char*, const char*, const char*);
  static void on_preupdate(void*, sqlite3*, int, const char*, const char*, sqlite3_int64, sqlite3_int64);
  StatementEffects* preparing_ = nullptr;
  sqlite3_int64 changes_before_ = 0;
  bool stepping_ = false;
  bool capture_enabled_ = false;
  bool capture_failed_ = false;
  static int on_wal_commit(void* ctx, sqlite3* db, const char* db_name, int n_pages);
  static void on_rollback(void* ctx);

  std::string db_path_;
  sqlite3* db_ = nullptr;
  std::shared_ptr<LtapStore> store_;
  QueryRouter router_;
  std::unique_ptr<LoadedPlugin> plugin_;

  TxnDeltaBuffer txn_buf_;
  int64_t last_data_version_ = 0;
  std::atomic<uint64_t> last_committed_lsn_{0};
  std::atomic<LtapStmt*> active_stmt_{nullptr};
};

}  // namespace ltap
