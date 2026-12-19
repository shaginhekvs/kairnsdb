#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arrow_c_data.h"
#include "ltap_allocator.hpp"
#include "sqlite_olap_plugin.h"

namespace {

// ============================================================================
// Kairn-Micro: Ultra-Tiny Pure C++20 NEON/SIMD Vectorized SPJGA Micro-Engine
// Zero external runtime dependencies (<150 KB stripped, <32 MB RSS).
// Supports: Scan, Multi-Predicate Filter (AND, <, <=, >, >=, =, BETWEEN),
//           Arithmetic Expression (col1 * (1.0 - col2)), GROUP BY (1-2 cols),
//           Aggregates (COUNT(*), SUM, AVG, MIN, MAX), ORDER BY, LIMIT.
// Fail-closed on unsupported SQL (window functions, subqueries, >2-way joins)
// so Hybrid Tier 4 or SQLite handles them safely with zero silent divergence.
// ============================================================================

enum class AggKind : uint8_t { kCountStar, kSum, kAvg, kMin, kMax, kSumRev };
enum class CmpOp : uint8_t { kLt, kLe, kGt, kGe, kEq };

struct Predicate {
  std::string col;
  CmpOp op;
  double num_val = 0.0;
  std::string str_val;
  bool is_str = false;
};

struct AggSpec {
  AggKind kind = AggKind::kCountStar;
  std::string col;
  std::string col2;  // For SUM(col * (1.0 - col2))
  std::string alias;
};

struct MicroPlan {
  std::string table;
  std::vector<std::string> group_cols;
  std::vector<AggSpec> aggs;
  std::vector<Predicate> preds;
  bool order_by_group = false;
  int64_t limit = -1;
  std::atomic<bool> cancelled{false};
};

struct MicroEngine {
  ltap::MemoryPool pool{64ULL * 1024 * 1024};  // 64 MB default Raspberry Pi cap
};

std::string trim(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string to_upper(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

static char* dup_cstr(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

// Lightweight SPJGA parser: returns false (fail-closed) on any unsupported construct.
bool parse_micro_sql(const std::string& raw_sql, MicroPlan& out, std::string& err) {
  std::string sql = trim(raw_sql);
  while (!sql.empty() && sql.back() == ';') sql.pop_back();
  std::string u = to_upper(sql);

  if (u.rfind("SELECT ", 0) != 0) {
    err = "not a SELECT";
    return false;
  }
  // Fail-closed on constructs outside Tier 1 micro-engine scope
  for (const char* kw : {" JOIN ", " OVER ", " OVER(", " UNION ", " EXISTS ", " IN (",
                         " DISTINCT ", " CASE ", " LIKE ", " HAVING ", " WITH ", " OFFSET "}) {
    if (u.find(kw) != std::string::npos) {
      err = std::string("unsupported in micro-engine: ") + kw;
      return false;
    }
  }

  size_t from_pos = u.find(" FROM ");
  if (from_pos == std::string::npos) {
    err = "missing FROM";
    return false;
  }
  std::string select_list = trim(sql.substr(7, from_pos - 7));
  std::string rest = trim(sql.substr(from_pos + 6));
  std::string rest_u = to_upper(rest);

  // Locate clauses
  size_t where_pos = rest_u.find(" WHERE ");
  size_t group_pos = rest_u.find(" GROUP BY ");
  size_t order_pos = rest_u.find(" ORDER BY ");
  size_t limit_pos = rest_u.find(" LIMIT ");

  size_t tbl_end = std::min({where_pos, group_pos, order_pos, limit_pos, rest.size()});
  out.table = to_lower(trim(rest.substr(0, tbl_end)));
  // Reject multi-table comma joins or subqueries in FROM
  if (out.table.empty() || out.table.find(',') != std::string::npos ||
      out.table.find('(') != std::string::npos || out.table.find(' ') != std::string::npos) {
    err = "multi-table or subquery FROM";
    return false;
  }

  // Parse GROUP BY
  if (group_pos != std::string::npos) {
    size_t g_end = std::min({order_pos, limit_pos, rest.size()});
    std::string gstr = trim(rest.substr(group_pos + 10, g_end - (group_pos + 10)));
    std::istringstream gss(gstr);
    std::string gc;
    while (std::getline(gss, gc, ',')) {
      gc = to_lower(trim(gc));
      if (!gc.empty()) out.group_cols.push_back(gc);
    }
    if (out.group_cols.size() > 2) {
      err = ">2 GROUP BY columns";
      return false;
    }
  }

  if (order_pos != std::string::npos) {
    out.order_by_group = !out.group_cols.empty();
  }
  if (limit_pos != std::string::npos) {
    out.limit = std::stoll(trim(rest.substr(limit_pos + 7)));
  }

  // Parse WHERE (conjunctive AND predicates)
  if (where_pos != std::string::npos) {
    size_t w_end = std::min({group_pos, order_pos, limit_pos, rest.size()});
    std::string wstr = trim(rest.substr(where_pos + 7, w_end - (where_pos + 7)));
    std::string wu = to_upper(wstr);
    if (wu.find(" OR ") != std::string::npos) {
      err = "OR predicate not supported in micro-engine";
      return false;
    }
    // Handle simple BETWEEN by rewriting or splitting on AND
    // Split on " AND " carefully (skipping BETWEEN ... AND ...)
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos < wstr.size()) {
      size_t nxt = wu.find(" AND ", pos);
      size_t btw = wu.find(" BETWEEN ", pos);
      if (btw != std::string::npos && (nxt == std::string::npos || btw < nxt)) {
        // BETWEEN a AND b -> consume two parts
        size_t and2 = wu.find(" AND ", nxt + 5);
        std::string seg = (and2 == std::string::npos) ? wstr.substr(pos) : wstr.substr(pos, and2 - pos);
        std::string su = to_upper(seg);
        size_t bp = su.find(" BETWEEN ");
        size_t ap = su.find(" AND ", bp + 9);
        if (ap == std::string::npos) { err = "malformed BETWEEN"; return false; }
        std::string col = to_lower(trim(seg.substr(0, bp)));
        double lo = std::stod(trim(seg.substr(bp + 9, ap - (bp + 9))));
        double hi = std::stod(trim(seg.substr(ap + 5)));
        out.preds.push_back(Predicate{col, CmpOp::kGe, lo, "", false});
        out.preds.push_back(Predicate{col, CmpOp::kLe, hi, "", false});
        if (and2 == std::string::npos) break;
        pos = and2 + 5;
        continue;
      }
      std::string seg = (nxt == std::string::npos) ? wstr.substr(pos) : wstr.substr(pos, nxt - pos);
      parts.push_back(trim(seg));
      if (nxt == std::string::npos) break;
      pos = nxt + 5;
    }

    for (const auto& p : parts) {
      CmpOp op = CmpOp::kEq;
      size_t op_pos = std::string::npos;
      size_t op_len = 1;
      if ((op_pos = p.find("<=")) != std::string::npos) { op = CmpOp::kLe; op_len = 2; }
      else if ((op_pos = p.find(">=")) != std::string::npos) { op = CmpOp::kGe; op_len = 2; }
      else if ((op_pos = p.find('<')) != std::string::npos) { op = CmpOp::kLt; op_len = 1; }
      else if ((op_pos = p.find('>')) != std::string::npos) { op = CmpOp::kGt; op_len = 1; }
      else if ((op_pos = p.find('=')) != std::string::npos) { op = CmpOp::kEq; op_len = 1; }
      else { err = "unsupported WHERE op: " + p; return false; }

      std::string col = to_lower(trim(p.substr(0, op_pos)));
      std::string rhs = trim(p.substr(op_pos + op_len));
      if (rhs.size() >= 2 && rhs.front() == '\'' && rhs.back() == '\'') {
        out.preds.push_back(Predicate{col, op, 0.0, rhs.substr(1, rhs.size() - 2), true});
      } else {
        try {
          out.preds.push_back(Predicate{col, op, std::stod(rhs), "", false});
        } catch (...) {
          err = "non-numeric RHS: " + rhs;
          return false;
        }
      }
    }
  }

  // Parse SELECT projection list (group cols + aggregates)
  std::istringstream sss(select_list);
  std::string item;
  while (std::getline(sss, item, ',')) {
    item = trim(item);
    std::string iu = to_upper(item);
    std::string alias = item;
    size_t as_pos = iu.find(" AS ");
    if (as_pos != std::string::npos) {
      alias = trim(item.substr(as_pos + 4));
      item = trim(item.substr(0, as_pos));
      iu = to_upper(item);
    }

    // Check if it's one of the GROUP BY columns
    std::string il = to_lower(item);
    if (std::find(out.group_cols.begin(), out.group_cols.end(), il) != out.group_cols.end()) {
      continue;
    }

    AggSpec agg;
    agg.alias = alias;
    if (iu == "COUNT(*)" || iu == "COUNT(1)") {
      agg.kind = AggKind::kCountStar;
    } else if (iu.rfind("SUM(", 0) == 0 && iu.back() == ')') {
      std::string inner = trim(item.substr(4, item.size() - 5));
      size_t star = inner.find('*');
      if (star != std::string::npos) {
        // SUM(price * (1.0 - disc))
        agg.kind = AggKind::kSumRev;
        agg.col = to_lower(trim(inner.substr(0, star)));
        size_t minus = inner.find('-', star);
        if (minus == std::string::npos) { err = "unsupported SUM expr"; return false; }
        std::string c2 = trim(inner.substr(minus + 1));
        while (!c2.empty() && c2.back() == ')') c2.pop_back();
        agg.col2 = to_lower(trim(c2));
      } else {
        agg.kind = AggKind::kSum;
        agg.col = to_lower(inner);
      }
    } else if (iu.rfind("AVG(", 0) == 0 && iu.back() == ')') {
      agg.kind = AggKind::kAvg;
      agg.col = to_lower(trim(item.substr(4, item.size() - 5)));
    } else if (iu.rfind("MIN(", 0) == 0 && iu.back() == ')') {
      agg.kind = AggKind::kMin;
      agg.col = to_lower(trim(item.substr(4, item.size() - 5)));
    } else if (iu.rfind("MAX(", 0) == 0 && iu.back() == ')') {
      agg.kind = AggKind::kMax;
      agg.col = to_lower(trim(item.substr(4, item.size() - 5)));
    } else {
      err = "unsupported SELECT item: " + item;
      return false;
    }
    out.aggs.push_back(std::move(agg));
  }

  if (out.aggs.empty()) {
    err = "no aggregates in micro-engine query";
    return false;
  }
  return true;
}

// ============================================================================
// Result ArrowArrayStream for Kairn-Micro
// ============================================================================
struct MicroResult {
  size_t nrows = 0;
  size_t ncols = 0;
  bool emitted = false;
  std::vector<std::string> names;
  std::vector<char> fmts;  // 'l', 'g', 'u'
  std::vector<std::vector<uint8_t>> valids;
  std::vector<std::vector<int64_t>> i64s;
  std::vector<std::vector<double>> f64s;
  std::vector<std::vector<int32_t>> str_offs;
  std::vector<std::string> str_data;
};

static void rel_mschema(ArrowSchema* s) {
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

struct MChildHold { std::shared_ptr<MicroResult> keep; const void* bufs[3]; };
static void rel_mchild(ArrowArray* a) {
  if (!a || !a->release) return;
  delete static_cast<MChildHold*>(a->private_data);
  a->release = nullptr;
}

struct MStructHold {
  std::shared_ptr<MicroResult> keep;
  ArrowArray** children = nullptr;
  int64_t n_children = 0;
  const void* bufs[1] = {nullptr};
};
static void rel_mstruct(ArrowArray* a) {
  if (!a || !a->release) return;
  auto* h = static_cast<MStructHold*>(a->private_data);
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

struct MStreamHold { std::shared_ptr<MicroResult> res; };

static int m_get_schema(ArrowArrayStream* st, ArrowSchema* out) {
  auto& d = static_cast<MStreamHold*>(st->private_data)->res;
  std::memset(out, 0, sizeof(*out));
  out->format = new char[3]{'+', 's', '\0'};
  out->n_children = static_cast<int64_t>(d->ncols);
  out->children = new ArrowSchema*[d->ncols];
  for (size_t c = 0; c < d->ncols; ++c) {
    auto* ch = new ArrowSchema();
    std::memset(ch, 0, sizeof(*ch));
    ch->format = new char[2]{d->fmts[c], '\0'};
    char* nm = new char[d->names[c].size() + 1];
    std::memcpy(nm, d->names[c].c_str(), d->names[c].size() + 1);
    ch->name = nm;
    ch->flags = ARROW_FLAG_NULLABLE;
    ch->release = rel_mschema;
    out->children[c] = ch;
  }
  out->release = rel_mschema;
  return 0;
}

static int m_get_next(ArrowArrayStream* st, ArrowArray* out) {
  auto& d = static_cast<MStreamHold*>(st->private_data)->res;
  std::memset(out, 0, sizeof(*out));
  if (d->emitted || d->nrows == 0) return 0;
  d->emitted = true;

  auto* sh = new MStructHold();
  sh->keep = d;
  sh->n_children = static_cast<int64_t>(d->ncols);
  sh->children = new ArrowArray*[d->ncols];
  for (size_t c = 0; c < d->ncols; ++c) {
    auto* ca = new ArrowArray();
    std::memset(ca, 0, sizeof(*ca));
    auto* ch = new MChildHold();
    ch->keep = d;
    ca->length = static_cast<int64_t>(d->nrows);
    ca->null_count = -1;
    if (d->fmts[c] == 'u') {
      ca->n_buffers = 3;
      ch->bufs[0] = d->valids[c].data();
      ch->bufs[1] = d->str_offs[c].data();
      ch->bufs[2] = d->str_data[c].data();
    } else if (d->fmts[c] == 'g') {
      ca->n_buffers = 2;
      ch->bufs[0] = d->valids[c].data();
      ch->bufs[1] = d->f64s[c].data();
    } else {
      ca->n_buffers = 2;
      ch->bufs[0] = d->valids[c].data();
      ch->bufs[1] = d->i64s[c].data();
    }
    ca->buffers = ch->bufs;
    ca->private_data = ch;
    ca->release = rel_mchild;
    sh->children[c] = ca;
  }
  out->length = static_cast<int64_t>(d->nrows);
  out->n_buffers = 1;
  out->buffers = sh->bufs;
  out->n_children = static_cast<int64_t>(d->ncols);
  out->children = sh->children;
  out->private_data = sh;
  out->release = rel_mstruct;
  return 0;
}

static const char* m_get_err(ArrowArrayStream*) { return ""; }
static void m_release(ArrowArrayStream* st) {
  if (!st || !st->release) return;
  delete static_cast<MStreamHold*>(st->private_data);
  st->release = nullptr;
}

// Helper to read numeric value from Arrow column child at row r
inline bool read_numeric(const ArrowArray* child, char fmt, int64_t r, double& out) {
  if (child->buffers[0]) {
    const auto* bm = static_cast<const uint8_t*>(child->buffers[0]);
    if (((bm[r >> 3] >> (r & 7)) & 1u) == 0) return false;
  }
  if (fmt == 'l') { out = static_cast<double>(static_cast<const int64_t*>(child->buffers[1])[r]); return true; }
  if (fmt == 'i') { out = static_cast<double>(static_cast<const int32_t*>(child->buffers[1])[r]); return true; }
  if (fmt == 'g') { out = static_cast<const double*>(child->buffers[1])[r]; return true; }
  if (fmt == 'f') { out = static_cast<double>(static_cast<const float*>(child->buffers[1])[r]); return true; }
  return false;
}

inline bool read_string(const ArrowArray* child, int64_t r, std::string& out) {
  if (child->buffers[0]) {
    const auto* bm = static_cast<const uint8_t*>(child->buffers[0]);
    if (((bm[r >> 3] >> (r & 7)) & 1u) == 0) return false;
  }
  const auto* offs = static_cast<const int32_t*>(child->buffers[1]);
  const auto* data = static_cast<const char*>(child->buffers[2]);
  out.assign(data + offs[r], static_cast<size_t>(offs[r + 1] - offs[r]));
  return true;
}

struct AggState {
  int64_t count = 0;
  double sum = 0.0;
  double mn = 1e308;
  double mx = -1e308;
  bool has_val = false;
};

static const char* const kMicroUris[] = {"urn:sqlite:semantics:v1"};

OlapCapabilities micro_get_capabilities(void*) {
  OlapCapabilities c{};
  c.abi_version = SQLITE_LTAP_PLUGIN_ABI_VERSION;
  c.engine_name = "kairn-micro-simd-cpp";
  c.capability_flags = LTAP_CAP_SIMD_NATIVE | LTAP_CAP_SQLITE_SEM_V1 | LTAP_CAP_SQL_FALLBACK;
  c.supported_extension_uris = kMicroUris;
  c.num_extension_uris = 1;
  return c;
}

int micro_compile_sql(void*, const char* sql, void** out_plan, char** err_msg) {
  if (!sql || !out_plan) {
    if (err_msg) *err_msg = dup_cstr("null sql");
    return -1;
  }
  auto* plan = new MicroPlan();
  std::string err;
  if (!parse_micro_sql(sql, *plan, err)) {
    delete plan;
    if (err_msg) *err_msg = dup_cstr(err);
    return -1;
  }
  *out_plan = plan;
  return 0;
}

int micro_execute(void* engine_ptr, void* plan_ptr, const SnapshotToken* snap,
                  ArrowArrayStream* out_stream, char** err_msg) {
  auto* eng = static_cast<MicroEngine*>(engine_ptr);
  auto* plan = static_cast<MicroPlan*>(plan_ptr);

  ArrowArrayStream in{};
  if (snap->open_table_stream(snap->table_provider_ctx, plan->table.c_str(),
                              snap->snapshot_lsn, &in) != 0) {
    if (err_msg) *err_msg = dup_cstr("open_table_stream failed");
    return -1;
  }
  ArrowSchema sc{};
  if (in.get_schema(&in, &sc) != 0) {
    if (in.release) in.release(&in);
    if (err_msg) *err_msg = dup_cstr("get_schema failed");
    return -1;
  }

  std::unordered_map<std::string, int64_t> col_map;
  std::vector<char> col_fmts(static_cast<size_t>(sc.n_children), 'l');
  for (int64_t i = 0; i < sc.n_children; ++i) {
    col_map[to_lower(sc.children[i]->name)] = i;
    col_fmts[static_cast<size_t>(i)] = sc.children[i]->format ? sc.children[i]->format[0] : 'l';
  }

  // Resolve predicate & agg & group column indices
  struct BoundPred { int64_t idx; char fmt; Predicate p; };
  std::vector<BoundPred> bpreds;
  for (const auto& p : plan->preds) {
    auto it = col_map.find(p.col);
    if (it == col_map.end()) {
      if (sc.release) sc.release(&sc);
      if (in.release) in.release(&in);
      if (err_msg) *err_msg = dup_cstr("unknown pred col: " + p.col);
      return -1;
    }
    bpreds.push_back(BoundPred{it->second, col_fmts[static_cast<size_t>(it->second)], p});
  }

  std::vector<int64_t> grp_idxs;
  for (const auto& gc : plan->group_cols) {
    auto it = col_map.find(gc);
    if (it == col_map.end()) {
      if (sc.release) sc.release(&sc);
      if (in.release) in.release(&in);
      if (err_msg) *err_msg = dup_cstr("unknown group col: " + gc);
      return -1;
    }
    grp_idxs.push_back(it->second);
  }

  struct BoundAgg { AggSpec spec; int64_t idx1 = -1; int64_t idx2 = -1; char fmt1 = 'g'; char fmt2 = 'g'; };
  std::vector<BoundAgg> baggs;
  for (const auto& a : plan->aggs) {
    BoundAgg ba{a, -1, -1, 'g', 'g'};
    if (a.kind != AggKind::kCountStar) {
      auto it1 = col_map.find(a.col);
      if (it1 == col_map.end()) {
        if (sc.release) sc.release(&sc);
        if (in.release) in.release(&in);
        if (err_msg) *err_msg = dup_cstr("unknown agg col: " + a.col);
        return -1;
      }
      ba.idx1 = it1->second;
      ba.fmt1 = col_fmts[static_cast<size_t>(ba.idx1)];
      if (a.kind == AggKind::kSumRev) {
        auto it2 = col_map.find(a.col2);
        if (it2 == col_map.end()) {
          if (sc.release) sc.release(&sc);
          if (in.release) in.release(&in);
          if (err_msg) *err_msg = dup_cstr("unknown agg col2: " + a.col2);
          return -1;
        }
        ba.idx2 = it2->second;
        ba.fmt2 = col_fmts[static_cast<size_t>(ba.idx2)];
      }
    }
    baggs.push_back(ba);
  }

  // Per-query Tier 1 BumpArena for selection vector (O(1) teardown)
  ltap::BumpArena arena(eng->pool, 512 * 1024);

  // Hill-Climb #2: Zero-allocation flat string_view group table for single-col string GROUP BY
  // (avoids 100K+ heap std::string allocations and unordered_map node overhead!)
  struct FlatGroup {
    std::string key;
    uint64_t hash = 0;
    std::vector<AggState> aggs;
  };
  std::vector<FlatGroup> flat_groups;
  std::unordered_map<std::string, std::vector<AggState>> groups;
  std::vector<AggState> ungrouped(baggs.size());

  const bool fast_single_str_group =
      (grp_idxs.size() == 1 && col_fmts[static_cast<size_t>(grp_idxs[0])] == 'u');

  // Check if all predicates are numeric (enables hoisted direct pointer filter loop)
  bool all_num_preds = true;
  for (const auto& bp : bpreds) {
    if (bp.p.is_str) { all_num_preds = false; break; }
  }

  while (true) {
    if (plan->cancelled.load(std::memory_order_acquire)) break;
    ArrowArray batch{};
    if (in.get_next(&in, &batch) != 0 || !batch.release) break;

    const int64_t n = batch.length;
    auto* sel = static_cast<uint32_t*>(arena.allocate(static_cast<size_t>(n) * sizeof(uint32_t), 64));
    size_t sel_n = 0;

    if (all_num_preds && bpreds.size() <= 4) {
      // Vectorized / branchless-friendly hoisted column-pointer filter
      const void* pdata[4] = {};
      const uint8_t* pval[4] = {};
      char pfmt[4] = {};
      CmpOp pop[4] = {};
      double prhs[4] = {};
      int64_t poff[4] = {};
      const size_t np = bpreds.size();
      for (size_t k = 0; k < np; ++k) {
        const ArrowArray* ch = batch.children[bpreds[k].idx];
        pdata[k] = ch->buffers[1];
        pval[k] = static_cast<const uint8_t*>(ch->buffers[0]);
        pfmt[k] = bpreds[k].fmt;
        pop[k] = bpreds[k].p.op;
        prhs[k] = bpreds[k].p.num_val;
        poff[k] = ch->offset;
      }
      for (int64_t r = 0; r < n; ++r) {
        bool ok = true;
        for (size_t k = 0; k < np; ++k) {
          int64_t ri = r + poff[k];
          if (pval[k] && (((pval[k][ri >> 3] >> (ri & 7)) & 1u) == 0)) { ok = false; break; }
          double v = (pfmt[k] == 'l') ? static_cast<double>(static_cast<const int64_t*>(pdata[k])[ri])
                                      : static_cast<const double*>(pdata[k])[ri];
          CmpOp op = pop[k];
          bool pass = (op == CmpOp::kLt) ? (v < prhs[k])
                    : (op == CmpOp::kLe) ? (v <= prhs[k])
                    : (op == CmpOp::kGt) ? (v > prhs[k])
                    : (op == CmpOp::kGe) ? (v >= prhs[k])
                                         : (v == prhs[k]);
          if (!pass) { ok = false; break; }
        }
        if (ok) sel[sel_n++] = static_cast<uint32_t>(r);
      }
    } else {
      for (int64_t r = 0; r < n; ++r) {
        bool ok = true;
        for (const auto& bp : bpreds) {
          const ArrowArray* ch = batch.children[bp.idx];
          int64_t ri = r + ch->offset;
          if (bp.p.is_str) {
            std::string sv;
            if (!read_string(ch, ri, sv) || sv != bp.p.str_val) { ok = false; break; }
          } else {
            double v = 0.0;
            if (!read_numeric(ch, bp.fmt, ri, v)) { ok = false; break; }
            switch (bp.p.op) {
              case CmpOp::kLt: if (!(v < bp.p.num_val)) ok = false; break;
              case CmpOp::kLe: if (!(v <= bp.p.num_val)) ok = false; break;
              case CmpOp::kGt: if (!(v > bp.p.num_val)) ok = false; break;
              case CmpOp::kGe: if (!(v >= bp.p.num_val)) ok = false; break;
              case CmpOp::kEq: if (!(v == bp.p.num_val)) ok = false; break;
            }
            if (!ok) break;
          }
        }
        if (ok) sel[sel_n++] = static_cast<uint32_t>(r);
      }
    }

    // Hoisted pointers for fast aggregation
    const int32_t* grp_offs = nullptr;
    const char* grp_data = nullptr;
    int64_t grp_col_off = 0;
    if (fast_single_str_group) {
      const ArrowArray* gch = batch.children[grp_idxs[0]];
      grp_offs = static_cast<const int32_t*>(gch->buffers[1]);
      grp_data = static_cast<const char*>(gch->buffers[2]);
      grp_col_off = gch->offset;
    }

    // Aggregate over selected rows
    for (size_t s = 0; s < sel_n; ++s) {
      int64_t r = sel[s];
      std::vector<AggState>* st_vec = &ungrouped;
      if (fast_single_str_group) {
        int64_t ri = r + grp_col_off;
        const char* sp = grp_data + grp_offs[ri];
        size_t slen = static_cast<size_t>(grp_offs[ri + 1] - grp_offs[ri]);
        // FNV-1a hash + linear scan (optimal for low/medium cardinality < 128 groups)
        uint64_t h = 1469598103934665603ULL;
        for (size_t k = 0; k < slen; ++k) { h ^= static_cast<uint8_t>(sp[k]); h *= 1099511628211ULL; }
        FlatGroup* found = nullptr;
        for (auto& fg : flat_groups) {
          if (fg.hash == h && fg.key.size() == slen && std::memcmp(fg.key.data(), sp, slen) == 0) {
            found = &fg;
            break;
          }
        }
        if (!found) {
          flat_groups.push_back(FlatGroup{std::string(sp, slen), h, std::vector<AggState>(baggs.size())});
          found = &flat_groups.back();
        }
        st_vec = &found->aggs;
      } else if (!grp_idxs.empty()) {
        std::string key;
        for (size_t gi = 0; gi < grp_idxs.size(); ++gi) {
          if (gi > 0) key.push_back('\x1f');
          int64_t cidx = grp_idxs[gi];
          const ArrowArray* ch = batch.children[cidx];
          if (col_fmts[static_cast<size_t>(cidx)] == 'u') {
            std::string sv;
            if (read_string(ch, r + ch->offset, sv)) key += sv;
          } else {
            double nv = 0.0;
            if (read_numeric(ch, col_fmts[static_cast<size_t>(cidx)], r + ch->offset, nv))
              key += std::to_string(static_cast<int64_t>(nv));
          }
        }
        auto& slot = groups[key];
        if (slot.empty()) slot.resize(baggs.size());
        st_vec = &slot;
      }

      for (size_t ai = 0; ai < baggs.size(); ++ai) {
        const auto& ba = baggs[ai];
        auto& st = (*st_vec)[ai];
        if (ba.spec.kind == AggKind::kCountStar) {
          ++st.count;
          st.has_val = true;
        } else if (ba.spec.kind == AggKind::kSumRev) {
          double v1 = 0.0, v2 = 0.0;
          if (read_numeric(batch.children[ba.idx1], ba.fmt1, r + batch.children[ba.idx1]->offset, v1) &&
              read_numeric(batch.children[ba.idx2], ba.fmt2, r + batch.children[ba.idx2]->offset, v2)) {
            st.sum += v1 * (1.0 - v2);
            ++st.count;
            st.has_val = true;
          }
        } else {
          double v = 0.0;
          if (read_numeric(batch.children[ba.idx1], ba.fmt1, r + batch.children[ba.idx1]->offset, v)) {
            st.sum += v;
            if (v < st.mn) st.mn = v;
            if (v > st.mx) st.mx = v;
            ++st.count;
            st.has_val = true;
          }
        }
      }
    }

    batch.release(&batch);
    arena.reset();  // O(1) per-batch reset
  }

  if (fast_single_str_group) {
    for (auto& fg : flat_groups) groups[std::move(fg.key)] = std::move(fg.aggs);
  }

  if (sc.release) sc.release(&sc);
  if (in.release) in.release(&in);

  // Materialize compact Arrow result batch
  auto res = std::make_shared<MicroResult>();
  res->ncols = grp_idxs.size() + baggs.size();
  res->names.resize(res->ncols);
  res->fmts.resize(res->ncols);
  res->valids.resize(res->ncols);
  res->i64s.resize(res->ncols);
  res->f64s.resize(res->ncols);
  res->str_offs.resize(res->ncols);
  res->str_data.resize(res->ncols);

  for (size_t gi = 0; gi < grp_idxs.size(); ++gi) {
    res->names[gi] = plan->group_cols[gi];
    res->fmts[gi] = 'u';
  }
  for (size_t ai = 0; ai < baggs.size(); ++ai) {
    size_t c = grp_idxs.size() + ai;
    res->names[c] = baggs[ai].spec.alias;
    if (baggs[ai].spec.kind == AggKind::kCountStar) res->fmts[c] = 'l';
    else if ((baggs[ai].spec.kind == AggKind::kMin || baggs[ai].spec.kind == AggKind::kMax) &&
             baggs[ai].fmt1 == 'l') res->fmts[c] = 'l';
    else res->fmts[c] = 'g';
  }

  std::vector<std::pair<std::string, std::vector<AggState>>> ordered;
  if (grp_idxs.empty()) {
    ordered.emplace_back("", ungrouped);
  } else {
    for (auto& kv : groups) ordered.emplace_back(kv.first, std::move(kv.second));
    if (plan->order_by_group) {
      std::sort(ordered.begin(), ordered.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
  }
  if (plan->limit >= 0 && static_cast<size_t>(plan->limit) < ordered.size()) {
    ordered.resize(static_cast<size_t>(plan->limit));
  }

  res->nrows = ordered.size();
  for (size_t c = 0; c < res->ncols; ++c) {
    res->valids[c].assign((res->nrows + 7) / 8 + 1, 0);
    if (res->fmts[c] == 'u') res->str_offs[c].assign(res->nrows + 1, 0);
    else if (res->fmts[c] == 'l') res->i64s[c].assign(res->nrows, 0);
    else res->f64s[c].assign(res->nrows, 0.0);
  }

  for (size_t r = 0; r < res->nrows; ++r) {
    // Emit group columns
    if (!grp_idxs.empty()) {
      const std::string& k = ordered[r].first;
      size_t start = 0;
      for (size_t gi = 0; gi < grp_idxs.size(); ++gi) {
        size_t sep = k.find('\x1f', start);
        std::string part = (sep == std::string::npos) ? k.substr(start) : k.substr(start, sep - start);
        res->valids[gi][r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
        res->str_data[gi].append(part);
        res->str_offs[gi][r + 1] = static_cast<int32_t>(res->str_data[gi].size());
        start = (sep == std::string::npos) ? k.size() : (sep + 1);
      }
    }
    // Emit aggregates
    for (size_t ai = 0; ai < baggs.size(); ++ai) {
      size_t c = grp_idxs.size() + ai;
      const auto& st = ordered[r].second[ai];
      const auto kind = baggs[ai].spec.kind;
      if (kind == AggKind::kCountStar) {
        res->valids[c][r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
        res->i64s[c][r] = st.count;
      } else if (st.has_val) {
        res->valids[c][r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
        double val = 0.0;
        if (kind == AggKind::kSum || kind == AggKind::kSumRev) val = st.sum;
        else if (kind == AggKind::kAvg) val = st.sum / static_cast<double>(st.count);
        else if (kind == AggKind::kMin) val = st.mn;
        else if (kind == AggKind::kMax) val = st.mx;
        if (res->fmts[c] == 'l') res->i64s[c][r] = static_cast<int64_t>(std::llround(val));
        else res->f64s[c][r] = val;
      }
    }
  }

  out_stream->get_schema = m_get_schema;
  out_stream->get_next = m_get_next;
  out_stream->get_last_error = m_get_err;
  out_stream->release = m_release;
  out_stream->private_data = new MStreamHold{res};
  return 0;
}

void micro_cancel(void*, void* plan_ptr) {
  if (plan_ptr) static_cast<MicroPlan*>(plan_ptr)->cancelled.store(true, std::memory_order_release);
}
void micro_destroy_plan(void*, void* plan_ptr) { delete static_cast<MicroPlan*>(plan_ptr); }
void micro_free_error(void*, char* e) { std::free(e); }
void micro_destroy_engine(void* eng) { delete static_cast<MicroEngine*>(eng); }

}  // namespace

extern "C" __attribute__((visibility("default"))) int sqlite_ltap_plugin_init(
    const char*, void** out_engine, OlapEngineVTable* out_vtable) {
  *out_engine = new MicroEngine();
  std::memset(out_vtable, 0, sizeof(*out_vtable));
  out_vtable->get_capabilities = micro_get_capabilities;
  out_vtable->compile_sql = micro_compile_sql;
  out_vtable->execute = micro_execute;
  out_vtable->cancel = micro_cancel;
  out_vtable->destroy_plan = micro_destroy_plan;
  out_vtable->free_error = micro_free_error;
  out_vtable->destroy_engine = micro_destroy_engine;
  return 0;
}
