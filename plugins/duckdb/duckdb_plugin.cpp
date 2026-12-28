#include <duckdb.h>

#include <algorithm>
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
  const SnapshotToken* active_snap = nullptr;
  bool use_appender_legacy = false;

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

// ---------------------------------------------------------------------------
// Zero-Copy Replacement Scan + Streaming Arrow Table Function (kairn_arrow_scan)
// Eliminates CREATE TEMP TABLE + row-by-row duckdb_appender materialization and
// honors DuckDB projection pushdown directly over Plane 1 ArrowArrayStreams.
// ---------------------------------------------------------------------------
struct KairnArrowBindData {
  std::string table_name;
  std::vector<char> col_formats;  // 'l', 'g', 'u', 'z'
  DuckDbEngine* engine = nullptr;
};

struct KairnArrowInitData {
  ArrowArrayStream stream{};
  bool stream_open = false;
  ArrowSchema schema{};
  bool schema_open = false;
  duckdb_arrow_converted_schema converted_schema = nullptr;
  ArrowArray cur_batch{};
  bool has_batch = false;
  int64_t batch_row_offset = 0;
  std::vector<idx_t> proj_cols;

  ~KairnArrowInitData() {
    if (has_batch && cur_batch.release) {
      cur_batch.release(&cur_batch);
    }
    if (converted_schema) {
      duckdb_destroy_arrow_converted_schema(&converted_schema);
    }
    if (schema_open && schema.release) {
      schema.release(&schema);
    }
    if (stream_open && stream.release) {
      stream.release(&stream);
    }
  }
};

static void destroy_bind_data(void* p) { delete static_cast<KairnArrowBindData*>(p); }
static void destroy_init_data(void* p) { delete static_cast<KairnArrowInitData*>(p); }

static duckdb_type arrow_fmt_to_duckdb_type(char fmt) {
  if (fmt == 'l' || fmt == 'i') return DUCKDB_TYPE_BIGINT;
  if (fmt == 'g' || fmt == 'f') return DUCKDB_TYPE_DOUBLE;
  if (fmt == 'u' || fmt == 'U') return DUCKDB_TYPE_VARCHAR;
  if (fmt == 'z' || fmt == 'Z') return DUCKDB_TYPE_BLOB;
  return DUCKDB_TYPE_BIGINT;
}

static void kairn_arrow_bind(duckdb_bind_info info) {
  auto* eng = static_cast<DuckDbEngine*>(duckdb_bind_get_extra_info(info));
  if (!eng || !eng->active_snap) {
    duckdb_bind_set_error(info, "kairn_arrow_scan: no active snapshot");
    return;
  }

  duckdb_value param = duckdb_bind_get_parameter(info, 0);
  char* tname_c = duckdb_get_varchar(param);
  std::string table_name = tname_c ? to_lower_str(tname_c) : "";
  if (tname_c) duckdb_free(tname_c);
  duckdb_destroy_value(&param);

  ArrowArrayStream stream{};
  if (eng->active_snap->open_table_stream(eng->active_snap->table_provider_ctx,
                                          table_name.c_str(),
                                          eng->active_snap->snapshot_lsn, &stream) != 0) {
    std::string msg = "kairn_arrow_scan: open_table_stream failed for " + table_name;
    duckdb_bind_set_error(info, msg.c_str());
    return;
  }

  ArrowSchema schema{};
  if (stream.get_schema(&stream, &schema) != 0) {
    if (stream.release) stream.release(&stream);
    duckdb_bind_set_error(info, "kairn_arrow_scan: get_schema failed");
    return;
  }

  auto* bdata = new KairnArrowBindData();
  bdata->table_name = table_name;
  bdata->engine = eng;
  bdata->col_formats.reserve(static_cast<size_t>(schema.n_children));

  for (int64_t i = 0; i < schema.n_children; ++i) {
    const char* cname = schema.children[i]->name ? schema.children[i]->name : "c";
    char fmt = (schema.children[i]->format && schema.children[i]->format[0])
                   ? schema.children[i]->format[0]
                   : 'l';
    bdata->col_formats.push_back(fmt);
    duckdb_logical_type lt = duckdb_create_logical_type(arrow_fmt_to_duckdb_type(fmt));
    duckdb_bind_add_result_column(info, cname, lt);
    duckdb_destroy_logical_type(&lt);
  }

  if (schema.release) schema.release(&schema);
  if (stream.release) stream.release(&stream);

  duckdb_bind_set_bind_data(info, bdata, destroy_bind_data);
}

static void kairn_arrow_init(duckdb_init_info info) {
  auto* bdata = static_cast<KairnArrowBindData*>(duckdb_init_get_bind_data(info));
  auto* eng = bdata ? bdata->engine : nullptr;
  if (!bdata || !eng || !eng->active_snap) {
    duckdb_init_set_error(info, "kairn_arrow_scan: missing bind data or snapshot");
    return;
  }

  auto* idata = new KairnArrowInitData();
  if (eng->active_snap->open_table_stream(eng->active_snap->table_provider_ctx,
                                          bdata->table_name.c_str(),
                                          eng->active_snap->snapshot_lsn, &idata->stream) != 0) {
    delete idata;
    duckdb_init_set_error(info, "kairn_arrow_scan: open_table_stream failed in init");
    return;
  }
  idata->stream_open = true;

  if (idata->stream.get_schema(&idata->stream, &idata->schema) == 0) {
    idata->schema_open = true;
    duckdb_error_data err = duckdb_schema_from_arrow(eng->con, &idata->schema, &idata->converted_schema);
    if (err) {
      duckdb_destroy_error_data(&err);
      idata->converted_schema = nullptr;
    }
  }

  idx_t proj_cnt = duckdb_init_get_column_count(info);
  idata->proj_cols.resize(proj_cnt);
  for (idx_t i = 0; i < proj_cnt; ++i) {
    idata->proj_cols[i] = duckdb_init_get_column_index(info, i);
  }

  duckdb_init_set_init_data(info, idata, destroy_init_data);
}

static void kairn_arrow_func(duckdb_function_info info, duckdb_data_chunk output) {
  auto* bdata = static_cast<KairnArrowBindData*>(duckdb_function_get_bind_data(info));
  auto* idata = static_cast<KairnArrowInitData*>(duckdb_function_get_init_data(info));
  auto* eng = bdata ? bdata->engine : nullptr;
  if (!bdata || !idata || !eng) {
    duckdb_data_chunk_set_size(output, 0);
    return;
  }

  const idx_t vec_size = duckdb_vector_size();
  const idx_t ncols = static_cast<idx_t>(bdata->col_formats.size());

  while (true) {
    if (!idata->has_batch) {
      std::memset(&idata->cur_batch, 0, sizeof(idata->cur_batch));
      if (idata->stream.get_next(&idata->stream, &idata->cur_batch) != 0) {
        duckdb_function_set_error(info, "input stream read failed");
        return;
      }
      if (!idata->cur_batch.release) {
        duckdb_data_chunk_set_size(output, 0);
        return;
      }
      if (idata->cur_batch.length == 0) {
        idata->cur_batch.release(&idata->cur_batch);
        continue;
      }
      idata->has_batch = true;
      idata->batch_row_offset = 0;
    }

    // Fast path: full zero-copy ownership transfer via duckdb_data_chunk_from_arrow
    // when the Arrow batch fits inside a single DuckDB DataChunk (<= vec_size).
    if (idata->batch_row_offset == 0 &&
        static_cast<idx_t>(idata->cur_batch.length) <= vec_size &&
        idata->converted_schema != nullptr) {
      duckdb_data_chunk arrow_chunk = nullptr;
      ArrowArray moved_batch = idata->cur_batch;
      std::memset(&idata->cur_batch, 0, sizeof(idata->cur_batch));
      idata->has_batch = false;

      duckdb_error_data err = duckdb_data_chunk_from_arrow(
          eng->con, &moved_batch, idata->converted_schema, &arrow_chunk);
      if (!err && arrow_chunk) {
        idx_t nrows = duckdb_data_chunk_get_size(arrow_chunk);
        for (idx_t out_c = 0; out_c < idata->proj_cols.size(); ++out_c) {
          idx_t col_idx = idata->proj_cols[out_c];
          if (col_idx >= ncols) continue;  // e.g. COUNT(*) virtual column
          duckdb_vector_reference_vector(
              duckdb_data_chunk_get_vector(output, out_c),
              duckdb_data_chunk_get_vector(arrow_chunk, col_idx));
        }
        duckdb_data_chunk_set_size(output, nrows);
        duckdb_destroy_data_chunk(&arrow_chunk);
        return;
      }
      if (err) duckdb_destroy_error_data(&err);
      if (moved_batch.release) moved_batch.release(&moved_batch);
      duckdb_function_set_error(info, "Arrow batch conversion failed");
      return;
    }

    // Streaming vectorized slice path for large L1 Arrow batches (> vec_size):
    // copies only projected columns in contiguous vector slices, zero temp table / DDL / appender.
    int64_t remaining = idata->cur_batch.length - idata->batch_row_offset;
    idx_t take = static_cast<idx_t>(std::min<int64_t>(remaining, static_cast<int64_t>(vec_size)));
    int64_t row_base = idata->batch_row_offset;

    for (idx_t out_c = 0; out_c < idata->proj_cols.size(); ++out_c) {
      idx_t col_idx = idata->proj_cols[out_c];
      if (col_idx >= ncols) continue;  // COUNT(*) virtual row-id projection

      const ArrowArray* child = idata->cur_batch.children[col_idx];
      int64_t src_base = row_base + child->offset;
      duckdb_vector dst_vec = duckdb_data_chunk_get_vector(output, out_c);
      char fmt = bdata->col_formats[col_idx];

      // Handle nulls if validity bitmap is present and batch has nulls
      const auto* bm = static_cast<const uint8_t*>(child->buffers[0]);
      uint64_t* dst_val = nullptr;
      if (bm && child->null_count != 0) {
        duckdb_vector_ensure_validity_writable(dst_vec);
        dst_val = duckdb_vector_get_validity(dst_vec);
      }

      if (fmt == 'l' || fmt == 'i') {
        auto* dst = static_cast<int64_t*>(duckdb_vector_get_data(dst_vec));
        const auto* src = static_cast<const int64_t*>(child->buffers[1]);
        std::memcpy(dst, src + src_base, take * sizeof(int64_t));
        if (dst_val) {
          for (idx_t r = 0; r < take; ++r) {
            int64_t idx = src_base + static_cast<int64_t>(r);
            if (((bm[idx >> 3] >> (idx & 7)) & 1u) == 0) {
              duckdb_validity_set_row_invalid(dst_val, r);
            }
          }
        }
      } else if (fmt == 'g' || fmt == 'f') {
        auto* dst = static_cast<double*>(duckdb_vector_get_data(dst_vec));
        const auto* src = static_cast<const double*>(child->buffers[1]);
        std::memcpy(dst, src + src_base, take * sizeof(double));
        if (dst_val) {
          for (idx_t r = 0; r < take; ++r) {
            int64_t idx = src_base + static_cast<int64_t>(r);
            if (((bm[idx >> 3] >> (idx & 7)) & 1u) == 0) {
              duckdb_validity_set_row_invalid(dst_val, r);
            }
          }
        }
      } else if (fmt == 'u' || fmt == 'U' || fmt == 'z' || fmt == 'Z') {
        const auto* offs = static_cast<const int32_t*>(child->buffers[1]);
        const auto* data = static_cast<const char*>(child->buffers[2]);
        for (idx_t r = 0; r < take; ++r) {
          int64_t idx = src_base + static_cast<int64_t>(r);
          if (bm && ((bm[idx >> 3] >> (idx & 7)) & 1u) == 0) {
            if (!dst_val) {
              duckdb_vector_ensure_validity_writable(dst_vec);
              dst_val = duckdb_vector_get_validity(dst_vec);
            }
            duckdb_validity_set_row_invalid(dst_val, r);
          } else {
            duckdb_vector_assign_string_element_len(
                dst_vec, r, data + offs[idx], static_cast<idx_t>(offs[idx + 1] - offs[idx]));
          }
        }
      }
    }

    idata->batch_row_offset += static_cast<int64_t>(take);
    if (idata->batch_row_offset >= idata->cur_batch.length) {
      idata->cur_batch.release(&idata->cur_batch);
      idata->has_batch = false;
      idata->batch_row_offset = 0;
    }
    duckdb_data_chunk_set_size(output, take);
    return;
  }
}

static void kairn_replacement_scan(duckdb_replacement_scan_info info,
                                   const char* table_name, void* data) {
  auto* eng = static_cast<DuckDbEngine*>(data);
  if (!eng || !eng->active_snap || !table_name) return;
  duckdb_replacement_scan_set_function_name(info, "kairn_arrow_scan");
  duckdb_value val = duckdb_create_varchar(table_name);
  duckdb_replacement_scan_add_parameter(info, val);
  duckdb_destroy_value(&val);
}

// Legacy Appender materializer (retained only for A/B benchmarking via KAIRN_DUCKDB_USE_APPENDER=1)
bool load_table_from_arrow_appender(duckdb_connection con, const std::string& table_name,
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
    if (stream.get_next(&stream, &batch) != 0) {
      err = "input stream read failed";
      duckdb_appender_destroy(&appender);
      if (schema.release) schema.release(&schema);
      if (stream.release) stream.release(&stream);
      return false;
    }
    if (!batch.release) break;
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
  caps.engine_name = "duckdb-2.0-zero-copy-arrow";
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

  struct SnapGuard {
    DuckDbEngine* e;
    ~SnapGuard() { e->active_snap = nullptr; }
  } guard{eng};

  if (eng->use_appender_legacy) {
    for (const auto& t : plan->tables) {
      std::string lerr;
      if (!load_table_from_arrow_appender(eng->con, t, snap, lerr)) {
        if (err_msg) *err_msg = dup_str(lerr);
        return -1;
      }
    }
  } else {
    eng->active_snap = snap;
  }

  duckdb_result res;
  if (duckdb_query(eng->con, plan->sql.c_str(), &res) == DuckDBError) {
    if (err_msg) *err_msg = dup_str(duckdb_result_error(&res) ? duckdb_result_error(&res) : "query error");
    duckdb_destroy_result(&res);
    return -1;
  }

  auto ds = std::make_shared<DuckResultStream>();
  ds->ncols = duckdb_column_count(&res);
  ds->nrows = 0;
  ds->col_names.resize(ds->ncols);
  ds->col_formats.resize(ds->ncols);
  ds->validities.resize(ds->ncols);
  ds->i64_cols.resize(ds->ncols);
  ds->f64_cols.resize(ds->ncols);
  ds->str_offs.resize(ds->ncols);
  ds->str_data.resize(ds->ncols);

  std::vector<duckdb_type> col_types(ds->ncols);
  for (idx_t c = 0; c < ds->ncols; ++c) {
    const char* nm = duckdb_column_name(&res, c);
    ds->col_names[c] = nm ? nm : ("c" + std::to_string(c));
    duckdb_type dt = duckdb_column_type(&res, c);
    col_types[c] = dt;
    if (dt == DUCKDB_TYPE_BIGINT || dt == DUCKDB_TYPE_INTEGER || dt == DUCKDB_TYPE_SMALLINT ||
        dt == DUCKDB_TYPE_TINYINT || dt == DUCKDB_TYPE_HUGEINT || dt == DUCKDB_TYPE_UBIGINT ||
        dt == DUCKDB_TYPE_UINTEGER || dt == DUCKDB_TYPE_USMALLINT || dt == DUCKDB_TYPE_UTINYINT) {
      ds->col_formats[c] = 'l';
    } else if (dt == DUCKDB_TYPE_DOUBLE || dt == DUCKDB_TYPE_FLOAT || dt == DUCKDB_TYPE_DECIMAL) {
      ds->col_formats[c] = 'g';
    } else {
      ds->col_formats[c] = 'u';
      ds->str_offs[c].push_back(0);
    }
  }

  // Vectorized chunk extraction via duckdb_fetch_chunk (avoids deprecated row-by-row API)
  while (true) {
    duckdb_data_chunk chunk = duckdb_fetch_chunk(res);
    if (!chunk) break;
    idx_t chunk_rows = duckdb_data_chunk_get_size(chunk);
    if (chunk_rows == 0) {
      duckdb_destroy_data_chunk(&chunk);
      break;
    }

    idx_t base_row = ds->nrows;
    ds->nrows += chunk_rows;
    size_t valid_bytes = (ds->nrows + 7) / 8 + 1;

    for (idx_t c = 0; c < ds->ncols; ++c) {
      ds->validities[c].resize(valid_bytes, 0);
      duckdb_vector vec = duckdb_data_chunk_get_vector(chunk, c);
      uint64_t* validity = duckdb_vector_get_validity(vec);
      void* vdata = duckdb_vector_get_data(vec);
      duckdb_type dt = col_types[c];

      if (ds->col_formats[c] == 'l') {
        ds->i64_cols[c].resize(ds->nrows, 0);
        for (idx_t r = 0; r < chunk_rows; ++r) {
          if (validity && !duckdb_validity_row_is_valid(validity, r)) continue;
          idx_t gr = base_row + r;
          ds->validities[c][gr >> 3] |= static_cast<uint8_t>(1u << (gr & 7u));
          int64_t val = 0;
          switch (dt) {
            case DUCKDB_TYPE_BIGINT: val = static_cast<const int64_t*>(vdata)[r]; break;
            case DUCKDB_TYPE_INTEGER: val = static_cast<const int32_t*>(vdata)[r]; break;
            case DUCKDB_TYPE_SMALLINT: val = static_cast<const int16_t*>(vdata)[r]; break;
            case DUCKDB_TYPE_TINYINT: val = static_cast<const int8_t*>(vdata)[r]; break;
            case DUCKDB_TYPE_UBIGINT: val = static_cast<int64_t>(static_cast<const uint64_t*>(vdata)[r]); break;
            case DUCKDB_TYPE_UINTEGER: val = static_cast<int64_t>(static_cast<const uint32_t*>(vdata)[r]); break;
            case DUCKDB_TYPE_USMALLINT: val = static_cast<int64_t>(static_cast<const uint16_t*>(vdata)[r]); break;
            case DUCKDB_TYPE_UTINYINT: val = static_cast<int64_t>(static_cast<const uint8_t*>(vdata)[r]); break;
            case DUCKDB_TYPE_HUGEINT: {
              duckdb_hugeint h = static_cast<const duckdb_hugeint*>(vdata)[r];
              val = static_cast<int64_t>(h.lower);
              break;
            }
            default: break;
          }
          ds->i64_cols[c][gr] = val;
        }
      } else if (ds->col_formats[c] == 'g') {
        ds->f64_cols[c].resize(ds->nrows, 0.0);
        double dec_scale = 1.0;
        duckdb_type dec_internal = DUCKDB_TYPE_INVALID;
        if (dt == DUCKDB_TYPE_DECIMAL) {
          duckdb_logical_type lt = duckdb_vector_get_column_type(vec);
          uint8_t scale = duckdb_decimal_scale(lt);
          dec_internal = duckdb_decimal_internal_type(lt);
          duckdb_destroy_logical_type(&lt);
          for (uint8_t s = 0; s < scale; ++s) dec_scale *= 10.0;
        }
        for (idx_t r = 0; r < chunk_rows; ++r) {
          if (validity && !duckdb_validity_row_is_valid(validity, r)) continue;
          idx_t gr = base_row + r;
          ds->validities[c][gr >> 3] |= static_cast<uint8_t>(1u << (gr & 7u));
          double val = 0.0;
          if (dt == DUCKDB_TYPE_DOUBLE) {
            val = static_cast<const double*>(vdata)[r];
          } else if (dt == DUCKDB_TYPE_FLOAT) {
            val = static_cast<double>(static_cast<const float*>(vdata)[r]);
          } else if (dt == DUCKDB_TYPE_DECIMAL) {
            if (dec_internal == DUCKDB_TYPE_SMALLINT) val = static_cast<const int16_t*>(vdata)[r] / dec_scale;
            else if (dec_internal == DUCKDB_TYPE_INTEGER) val = static_cast<const int32_t*>(vdata)[r] / dec_scale;
            else if (dec_internal == DUCKDB_TYPE_BIGINT) val = static_cast<const int64_t*>(vdata)[r] / dec_scale;
            else if (dec_internal == DUCKDB_TYPE_HUGEINT) {
              val = duckdb_hugeint_to_double(static_cast<const duckdb_hugeint*>(vdata)[r]) / dec_scale;
            }
          }
          ds->f64_cols[c][gr] = val;
        }
      } else {
        ds->str_offs[c].reserve(ds->nrows + 1);
        if (dt == DUCKDB_TYPE_VARCHAR) {
          auto* strs = static_cast<duckdb_string_t*>(vdata);
          for (idx_t r = 0; r < chunk_rows; ++r) {
            idx_t gr = base_row + r;
            if (!validity || duckdb_validity_row_is_valid(validity, r)) {
              ds->validities[c][gr >> 3] |= static_cast<uint8_t>(1u << (gr & 7u));
              uint32_t len = duckdb_string_t_length(strs[r]);
              const char* ptr = duckdb_string_t_data(&strs[r]);
              ds->str_data[c].append(ptr, len);
            }
            ds->str_offs[c].push_back(static_cast<int32_t>(ds->str_data[c].size()));
          }
        } else {
          for (idx_t r = 0; r < chunk_rows; ++r) {
            idx_t gr = base_row + r;
            if (!validity || duckdb_validity_row_is_valid(validity, r)) {
              ds->validities[c][gr >> 3] |= static_cast<uint8_t>(1u << (gr & 7u));
              if (dt == DUCKDB_TYPE_BOOLEAN) {
                ds->str_data[c].append(static_cast<const bool*>(vdata)[r] ? "true" : "false");
              }
            }
            ds->str_offs[c].push_back(static_cast<int32_t>(ds->str_data[c].size()));
          }
        }
      }
    }
    duckdb_destroy_data_chunk(&chunk);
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
  const char* legacy_env = std::getenv("KAIRN_DUCKDB_USE_APPENDER");
  eng->use_appender_legacy = (legacy_env && std::strcmp(legacy_env, "1") == 0);

  if (duckdb_open(nullptr, &eng->db) == DuckDBError) {
    delete eng;
    return -1;
  }
  if (duckdb_connect(eng->db, &eng->con) == DuckDBError) {
    delete eng;
    return -1;
  }

  // Register kairn_arrow_scan table function + replacement scan for zero-copy Arrow streaming
  duckdb_table_function tf = duckdb_create_table_function();
  duckdb_table_function_set_name(tf, "kairn_arrow_scan");
  duckdb_logical_type vt = duckdb_create_logical_type(DUCKDB_TYPE_VARCHAR);
  duckdb_table_function_add_parameter(tf, vt);
  duckdb_destroy_logical_type(&vt);
  duckdb_table_function_set_extra_info(tf, eng, nullptr);
  duckdb_table_function_set_bind(tf, kairn_arrow_bind);
  duckdb_table_function_set_init(tf, kairn_arrow_init);
  duckdb_table_function_set_function(tf, kairn_arrow_func);
  duckdb_table_function_supports_projection_pushdown(tf, true);
  duckdb_register_table_function(eng->con, tf);
  duckdb_destroy_table_function(&tf);

  duckdb_add_replacement_scan(eng->db, kairn_replacement_scan, eng, nullptr);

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
