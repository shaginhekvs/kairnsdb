#include <duckdb.h>

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "arrow_c_data.h"
#include "sqlite_olap_plugin.h"

namespace {

struct DuckDbEngine {
  duckdb_database db = nullptr;
  duckdb_connection con = nullptr;
  std::mutex mu;

  ~DuckDbEngine() {
    if (con) duckdb_disconnect(&con);
    if (db) duckdb_close(&db);
  }
};

struct DuckDbPlan {
  std::string sql;
  std::vector<std::string> tables;
  std::atomic<bool> cancelled{false};
};

std::string to_lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string to_upper_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

std::vector<std::string> find_tables(const std::string& sql) {
  std::vector<std::string> out;
  std::istringstream iss(sql);
  std::vector<std::string> toks;
  std::string t;
  while (iss >> t) toks.push_back(t);
  for (size_t i = 0; i + 1 < toks.size(); ++i) {
    std::string u = to_upper_str(toks[i]);
    if (u == "FROM" || u == "JOIN") {
      std::string c = toks[i + 1];
      while (!c.empty() && (c.back() == ',' || c.back() == ';' || c.back() == ')')) c.pop_back();
      while (!c.empty() && (c.front() == '"' || c.front() == '`')) c.erase(c.begin());
      while (!c.empty() && (c.back() == '"' || c.back() == '`')) c.pop_back();
      if (!c.empty() && c.front() != '(') {
        std::string lc = to_lower_str(c);
        if (std::find(out.begin(), out.end(), lc) == out.end()) out.push_back(lc);
      }
    }
  }
  return out;
}

// Materializes a SnapshotToken's ArrowArrayStream into a DuckDB in-memory table via Appender.
bool load_table_from_arrow(duckdb_connection con, const std::string& table_name,
                           const SnapshotToken* snap, std::string& err) {
  ArrowArrayStream stream{};
  if (snap->open_table_stream(snap->table_provider_ctx, table_name.c_str(),
                              snap->snapshot_lsn, &stream) != 0) {
    err = "open_table_stream failed for " + table_name;
    return false;
  }

  ArrowSchema schema{};
  if (stream.get_schema(&stream, &schema) != 0) {
    if (stream.release) stream.release(&stream);
    err = "get_schema failed for " + table_name;
    return false;
  }

  std::ostringstream ddl;
  ddl << "CREATE OR REPLACE TEMP TABLE \"" << table_name << "\" (";
  for (int64_t i = 0; i < schema.n_children; ++i) {
    if (i > 0) ddl << ", ";
    const char* cname = schema.children[i]->name ? schema.children[i]->name : "c";
    const char* fmt = schema.children[i]->format ? schema.children[i]->format : "l";
    ddl << "\"" << cname << "\" ";
    if (fmt[0] == 'l' || fmt[0] == 'i') ddl << "BIGINT";
    else if (fmt[0] == 'g' || fmt[0] == 'f') ddl << "DOUBLE";
    else if (fmt[0] == 'u' || fmt[0] == 'U') ddl << "VARCHAR";
    else if (fmt[0] == 'z' || fmt[0] == 'Z') ddl << "BLOB";
    else ddl << "BIGINT";
  }
  ddl << ");";

  duckdb_result res;
  if (duckdb_query(con, ddl.str().c_str(), &res) == DuckDBError) {
    err = duckdb_result_error(&res) ? duckdb_result_error(&res) : "DDL error";
    duckdb_destroy_result(&res);
    if (schema.release) schema.release(&schema);
    if (stream.release) stream.release(&stream);
    return false;
  }
  duckdb_destroy_result(&res);

  duckdb_appender appender = nullptr;
  if (duckdb_appender_create(con, nullptr, table_name.c_str(), &appender) == DuckDBError) {
    err = "duckdb_appender_create failed";
    if (schema.release) schema.release(&schema);
    if (stream.release) stream.release(&stream);
    return false;
  }

  while (true) {
    ArrowArray batch{};
    if (stream.get_next(&stream, &batch) != 0 || !batch.release) break;
    for (int64_t r = 0; r < batch.length; ++r) {
      for (int64_t c = 0; c < batch.n_children; ++c) {
        const ArrowArray* child = batch.children[c];
        int64_t idx = r + child->offset;
        bool is_null = false;
        if (child->buffers[0]) {
          const auto* bm = static_cast<const uint8_t*>(child->buffers[0]);
          if (((bm[idx >> 3] >> (idx & 7)) & 1u) == 0) is_null = true;
        }
        if (is_null) {
          duckdb_append_null(appender);
          continue;
        }
        const char* fmt = schema.children[c]->format;
        if (fmt[0] == 'l') {
          duckdb_append_int64(appender, static_cast<const int64_t*>(child->buffers[1])[idx]);
        } else if (fmt[0] == 'g') {
          duckdb_append_double(appender, static_cast<const double*>(child->buffers[1])[idx]);
        } else if (fmt[0] == 'u') {
          const auto* offs = static_cast<const int32_t*>(child->buffers[1]);
          const auto* data = static_cast<const char*>(child->buffers[2]);
          duckdb_append_varchar_length(appender, data + offs[idx],
                                       static_cast<idx_t>(offs[idx + 1] - offs[idx]));
        } else if (fmt[0] == 'z') {
          const auto* offs = static_cast<const int32_t*>(child->buffers[1]);
          const auto* data = static_cast<const char*>(child->buffers[2]);
          duckdb_append_blob(appender, data + offs[idx],
                             static_cast<idx_t>(offs[idx + 1] - offs[idx]));
        } else {
          duckdb_append_null(appender);
        }
      }
      duckdb_appender_end_row(appender);
    }
    batch.release(&batch);
  }
  duckdb_appender_destroy(&appender);
  if (schema.release) schema.release(&schema);
  if (stream.release) stream.release(&stream);
  return true;
}

// Result ArrowArrayStream wrapping a materialized DuckDB result
struct DuckResultStream {
  idx_t nrows = 0;
  idx_t ncols = 0;
  bool emitted = false;
  std::vector<std::string> col_names;
  std::vector<char> col_formats;  // 'l', 'g', 'u'
  std::vector<std::vector<uint8_t>> validities;
  std::vector<std::vector<int64_t>> i64_cols;
  std::vector<std::vector<double>> f64_cols;
  std::vector<std::vector<int32_t>> str_offs;
  std::vector<std::string> str_data;
};

static void release_duck_schema(ArrowSchema* s) {
  if (!s || !s->release) return;
  if (s->children) {
    for (int64_t i = 0; i < s->n_children; ++i) {
      if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
      delete s->children[i];
    }
    delete[] s->children;
  }
  delete[] const_cast<char*>(s->name);
  delete[] const_cast<char*>(s->format);
  s->release = nullptr;
}

struct DuckChildHolder {
  std::shared_ptr<DuckResultStream> keep;
  const void* buffers[3];
};

static void release_duck_child(ArrowArray* a) {
  if (!a || !a->release) return;
  delete static_cast<DuckChildHolder*>(a->private_data);
  a->release = nullptr;
}

struct DuckStructHolder {
  std::shared_ptr<DuckResultStream> keep;
  ArrowArray** children = nullptr;
  int64_t n_children = 0;
  const void* buffers[1] = {nullptr};
};

static void release_duck_struct(ArrowArray* a) {
  if (!a || !a->release) return;
  auto* h = static_cast<DuckStructHolder*>(a->private_data);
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

struct DuckStreamHolder {
  std::shared_ptr<DuckResultStream> data;
};

static int duck_stream_get_schema(ArrowArrayStream* st, ArrowSchema* out) {
  auto& d = static_cast<DuckStreamHolder*>(st->private_data)->data;
  std::memset(out, 0, sizeof(*out));
  char* root_fmt = new char[3]{'+', 's', '\0'};
  out->format = root_fmt;
  out->n_children = static_cast<int64_t>(d->ncols);
  out->children = new ArrowSchema*[d->ncols];
  for (idx_t c = 0; c < d->ncols; ++c) {
    auto* ch = new ArrowSchema();
    std::memset(ch, 0, sizeof(*ch));
    char* fmt = new char[2]{d->col_formats[c], '\0'};
    char* nm = new char[d->col_names[c].size() + 1];
    std::memcpy(nm, d->col_names[c].c_str(), d->col_names[c].size() + 1);
    ch->format = fmt;
    ch->name = nm;
    ch->flags = ARROW_FLAG_NULLABLE;
    ch->release = release_duck_schema;
    out->children[c] = ch;
  }
  out->release = release_duck_schema;
  return 0;
}

static int duck_stream_get_next(ArrowArrayStream* st, ArrowArray* out) {
  auto& d = static_cast<DuckStreamHolder*>(st->private_data)->data;
  std::memset(out, 0, sizeof(*out));
  if (d->emitted || d->nrows == 0) return 0;
  d->emitted = true;

  auto* sh = new DuckStructHolder();
  sh->keep = d;
  sh->n_children = static_cast<int64_t>(d->ncols);
  sh->children = new ArrowArray*[d->ncols];
  for (idx_t c = 0; c < d->ncols; ++c) {
    auto* ca = new ArrowArray();
    std::memset(ca, 0, sizeof(*ca));
    auto* ch = new DuckChildHolder();
    ch->keep = d;
    ca->length = static_cast<int64_t>(d->nrows);
    ca->null_count = -1;
    if (d->col_formats[c] == 'u') {
      ca->n_buffers = 3;
      ch->buffers[0] = d->validities[c].data();
      ch->buffers[1] = d->str_offs[c].data();
      ch->buffers[2] = d->str_data[c].data();
    } else if (d->col_formats[c] == 'g') {
      ca->n_buffers = 2;
      ch->buffers[0] = d->validities[c].data();
      ch->buffers[1] = d->f64_cols[c].data();
    } else {
      ca->n_buffers = 2;
      ch->buffers[0] = d->validities[c].data();
      ch->buffers[1] = d->i64_cols[c].data();
    }
    ca->buffers = ch->buffers;
    ca->private_data = ch;
    ca->release = release_duck_child;
    sh->children[c] = ca;
  }
  out->length = static_cast<int64_t>(d->nrows);
  out->n_buffers = 1;
  out->buffers = sh->buffers;
  out->n_children = static_cast<int64_t>(d->ncols);
  out->children = sh->children;
  out->private_data = sh;
  out->release = release_duck_struct;
  return 0;
}

static const char* duck_stream_err(ArrowArrayStream*) { return ""; }
static void duck_stream_release(ArrowArrayStream* st) {
  if (!st || !st->release) return;
  delete static_cast<DuckStreamHolder*>(st->private_data);
  st->release = nullptr;
}

static char* dup_str(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

static const char* const kDuckUris[] = {"urn:sqlite:semantics:v1"};

OlapCapabilities duck_get_capabilities(void*) {
  OlapCapabilities caps{};
  caps.abi_version = SQLITE_LTAP_PLUGIN_ABI_VERSION;
  caps.engine_name = "duckdb-2.0-cpp";
  caps.capability_flags = LTAP_CAP_SQL_FALLBACK | LTAP_CAP_SQLITE_SEM_V1 | LTAP_CAP_SPILL_TO_DISK;
  caps.supported_extension_uris = kDuckUris;
  caps.num_extension_uris = 1;
  return caps;
}

int duck_compile_sql(void*, const char* sql, void** out_plan, char** err_msg) {
  if (!sql || !out_plan) {
    if (err_msg) *err_msg = dup_str("null sql");
    return -1;
  }
  auto* p = new DuckDbPlan();
  p->sql = sql;
  p->tables = find_tables(p->sql);
  *out_plan = p;
  return 0;
}

int duck_execute(void* engine_ptr, void* plan_ptr, const SnapshotToken* snap,
                 ArrowArrayStream* out_stream, char** err_msg) {
  auto* eng = static_cast<DuckDbEngine*>(engine_ptr);
  auto* plan = static_cast<DuckDbPlan*>(plan_ptr);
  std::lock_guard<std::mutex> lk(eng->mu);

  for (const auto& t : plan->tables) {
    std::string lerr;
    if (!load_table_from_arrow(eng->con, t, snap, lerr)) {
      if (err_msg) *err_msg = dup_str(lerr);
      return -1;
    }
  }

  duckdb_result res;
  if (duckdb_query(eng->con, plan->sql.c_str(), &res) == DuckDBError) {
    if (err_msg) *err_msg = dup_str(duckdb_result_error(&res) ? duckdb_result_error(&res) : "query error");
    duckdb_destroy_result(&res);
    return -1;
  }

  auto ds = std::make_shared<DuckResultStream>();
  ds->ncols = duckdb_column_count(&res);
  ds->nrows = duckdb_row_count(&res);
  ds->col_names.resize(ds->ncols);
  ds->col_formats.resize(ds->ncols);
  ds->validities.resize(ds->ncols);
  ds->i64_cols.resize(ds->ncols);
  ds->f64_cols.resize(ds->ncols);
  ds->str_offs.resize(ds->ncols);
  ds->str_data.resize(ds->ncols);

  for (idx_t c = 0; c < ds->ncols; ++c) {
    const char* nm = duckdb_column_name(&res, c);
    ds->col_names[c] = nm ? nm : ("c" + std::to_string(c));
    duckdb_type dt = duckdb_column_type(&res, c);
    if (dt == DUCKDB_TYPE_BIGINT || dt == DUCKDB_TYPE_INTEGER || dt == DUCKDB_TYPE_SMALLINT ||
        dt == DUCKDB_TYPE_TINYINT || dt == DUCKDB_TYPE_HUGEINT || dt == DUCKDB_TYPE_UBIGINT) {
      ds->col_formats[c] = 'l';
      ds->i64_cols[c].assign(ds->nrows, 0);
    } else if (dt == DUCKDB_TYPE_DOUBLE || dt == DUCKDB_TYPE_FLOAT || dt == DUCKDB_TYPE_DECIMAL) {
      ds->col_formats[c] = 'g';
      ds->f64_cols[c].assign(ds->nrows, 0.0);
    } else {
      ds->col_formats[c] = 'u';
      ds->str_offs[c].assign(ds->nrows + 1, 0);
    }
    ds->validities[c].assign((ds->nrows + 7) / 8 + 1, 0);
  }

  for (idx_t r = 0; r < ds->nrows; ++r) {
    for (idx_t c = 0; c < ds->ncols; ++c) {
      if (duckdb_value_is_null(&res, c, r)) {
        if (ds->col_formats[c] == 'u') ds->str_offs[c][r + 1] = ds->str_offs[c][r];
        continue;
      }
      ds->validities[c][r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
      if (ds->col_formats[c] == 'l') {
        ds->i64_cols[c][r] = duckdb_value_int64(&res, c, r);
      } else if (ds->col_formats[c] == 'g') {
        ds->f64_cols[c][r] = duckdb_value_double(&res, c, r);
      } else {
        char* s = duckdb_value_varchar(&res, c, r);
        if (s) {
          ds->str_data[c].append(s);
          duckdb_free(s);
        }
        ds->str_offs[c][r + 1] = static_cast<int32_t>(ds->str_data[c].size());
      }
    }
  }
  duckdb_destroy_result(&res);

  auto* holder = new DuckStreamHolder{ds};
  out_stream->get_schema = duck_stream_get_schema;
  out_stream->get_next = duck_stream_get_next;
  out_stream->get_last_error = duck_stream_err;
  out_stream->release = duck_stream_release;
  out_stream->private_data = holder;
  return 0;
}

void duck_cancel(void* engine_ptr, void* plan_ptr) {
  auto* eng = static_cast<DuckDbEngine*>(engine_ptr);
  auto* plan = static_cast<DuckDbPlan*>(plan_ptr);
  if (plan) plan->cancelled.store(true, std::memory_order_release);
  if (eng && eng->con) duckdb_interrupt(eng->con);
}

void duck_destroy_plan(void*, void* plan_ptr) { delete static_cast<DuckDbPlan*>(plan_ptr); }
void duck_free_error(void*, char* err_msg) { std::free(err_msg); }
void duck_destroy_engine(void* engine_ptr) { delete static_cast<DuckDbEngine*>(engine_ptr); }

}  // namespace

extern "C" int sqlite_ltap_plugin_init(const char* /*config_json*/,
                                       void** out_engine,
                                       OlapEngineVTable* out_vtable) {
  auto* eng = new DuckDbEngine();
  if (duckdb_open(nullptr, &eng->db) == DuckDBError) {
    delete eng;
    return -1;
  }
  if (duckdb_connect(eng->db, &eng->con) == DuckDBError) {
    delete eng;
    return -1;
  }
  *out_engine = eng;
  std::memset(out_vtable, 0, sizeof(*out_vtable));
  out_vtable->get_capabilities = duck_get_capabilities;
  out_vtable->compile_sql = duck_compile_sql;
  out_vtable->execute = duck_execute;
  out_vtable->cancel = duck_cancel;
  out_vtable->destroy_plan = duck_destroy_plan;
  out_vtable->free_error = duck_free_error;
  out_vtable->destroy_engine = duck_destroy_engine;
  return 0;
}
