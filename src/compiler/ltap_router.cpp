#include "ltap_router.hpp"

#include <algorithm>
#include <cctype>
#include <regex>
#include <sstream>

namespace ltap {

const char* fallback_reason_str(FallbackReason r) {
  switch (r) {
    case FallbackReason::kNone: return "NONE";
    case FallbackReason::kNotSelect: return "NOT_SELECT";
    case FallbackReason::kDirtyOpenTransaction: return "DIRTY_OPEN_TXN";
    case FallbackReason::kExternalWriterDetected: return "EXTERNAL_WRITER";
    case FallbackReason::kUnknownTable: return "UNKNOWN_TABLE";
    case FallbackReason::kTempSchema: return "TEMP_SCHEMA";
    case FallbackReason::kStaleSnapshot: return "STALE_SNAPSHOT";
    case FallbackReason::kWithoutRowidTable: return "WITHOUT_ROWID";
    case FallbackReason::kBelowRowThreshold: return "BELOW_ROW_THRESHOLD";
    case FallbackReason::kMixedColumnTypeUnsafe: return "MIXED_COLUMN_TYPE_UNSAFE";
    case FallbackReason::kUnsupportedSqlConstruct: return "UNSUPPORTED_SQL_CONSTRUCT";
    case FallbackReason::kBareGroupByColumn: return "BARE_GROUP_BY_COLUMN";
    case FallbackReason::kBindTypeDrift: return "BIND_TYPE_DRIFT";
    case FallbackReason::kBackendLacksCapability: return "BACKEND_LACKS_CAPABILITY";
    case FallbackReason::kSqliteIndexFastPath: return "SQLITE_INDEX_FAST_PATH";
    case FallbackReason::kCustomCollationUnsafe: return "CUSTOM_COLLATION_UNSAFE";
  }
  return "UNKNOWN";
}

namespace {

std::string to_upper(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trim_left(const std::string& s) {
  size_t i = 0;
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  return s.substr(i);
}

bool contains_word(const std::string& upper_sql, const std::string& word) {
  size_t pos = 0;
  while ((pos = upper_sql.find(word, pos)) != std::string::npos) {
    bool left_ok = (pos == 0) || (!std::isalnum(static_cast<unsigned char>(upper_sql[pos - 1])) &&
                                  upper_sql[pos - 1] != '_');
    size_t end = pos + word.size();
    bool right_ok = (end >= upper_sql.size()) ||
                    (!std::isalnum(static_cast<unsigned char>(upper_sql[end])) &&
                     upper_sql[end] != '_');
    if (left_ok && right_ok) return true;
    pos = end;
  }
  return false;
}

std::vector<std::string> extract_table_names(const std::string& sql) {
  std::vector<std::string> out;
  std::istringstream iss(sql);
  std::vector<std::string> tokens;
  std::string tok;
  while (iss >> tok) tokens.push_back(tok);

  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    std::string u = to_upper(tokens[i]);
    if (u == "FROM" || u == "JOIN") {
      std::string cand = tokens[i + 1];
      // Strip trailing punctuation like commas, parens, semicolons
      while (!cand.empty() && (cand.back() == ',' || cand.back() == ';' || cand.back() == ')'))
        cand.pop_back();
      while (!cand.empty() && (cand.front() == '"' || cand.front() == '`' || cand.front() == '['))
        cand.erase(cand.begin());
      while (!cand.empty() && (cand.back() == '"' || cand.back() == '`' || cand.back() == ']'))
        cand.pop_back();
      if (!cand.empty() && cand.front() != '(') {
        std::string lc = to_lower(cand);
        if (std::find(out.begin(), out.end(), lc) == out.end()) {
          out.push_back(lc);
        }
      }
    }
  }
  return out;
}

}  // namespace

RouteResult QueryRouter::route(const std::string& sql,
                               const Manifest& manifest,
                               bool in_dirty_transaction,
                               bool external_writer_detected,
                               uint64_t backend_capabilities) const {
  RouteResult res;
  std::string trimmed = trim_left(sql);
  std::string upper = to_upper(trimmed);
  res.normalized_sql = trimmed;

  // Guard 1: Only read-only SELECT / WITH queries can route to OLAP
  bool starts_select = (upper.rfind("SELECT", 0) == 0) || (upper.rfind("WITH", 0) == 0);
  if (!starts_select) {
    res.reason = FallbackReason::kNotSelect;
    return res;
  }

  // Guard 2 (Saboteur #7): Open dirty transaction -> unconditionally route to SQLite (RYOW + no deadlock)
  if (in_dirty_transaction) {
    res.reason = FallbackReason::kDirtyOpenTransaction;
    return res;
  }

  // Guard 3 (Saboteur #3): External multi-process writer detected -> fail-closed
  if (external_writer_detected) {
    res.reason = FallbackReason::kExternalWriterDetected;
    return res;
  }

  // Guard 4: Fail-closed on unsupported SQLite constructs (recursive CTE, custom PRAGMA,
  // sqlite_master, GLOB, REGEXP, COLLATE, FTS5 MATCH, JSON1 functions/operators)
  if (contains_word(upper, "RECURSIVE") || contains_word(upper, "SQLITE_MASTER") ||
      contains_word(upper, "SQLITE_SCHEMA") || contains_word(upper, "SQLITE_TEMP_MASTER") ||
      contains_word(upper, "GLOB") || contains_word(upper, "REGEXP") ||
      contains_word(upper, "COLLATE") || contains_word(upper, "MATCH") ||
      upper.find("TOTAL(") != std::string::npos ||
      upper.find("JSON_") != std::string::npos ||
      upper.find("->") != std::string::npos) {
    res.reason = FallbackReason::kUnsupportedSqlConstruct;
    return res;
  }

  // Guard 5: Backend capability check
  if ((backend_capabilities & (LTAP_CAP_SUBSTRAIT_V1 | LTAP_CAP_SQL_FALLBACK)) == 0) {
    res.reason = FallbackReason::kBackendLacksCapability;
    return res;
  }

  // Guard 6: Extract referenced tables and validate LTAP residency + homogeneity + row threshold
  res.referenced_tables = extract_table_names(trimmed);
  if (res.referenced_tables.empty()) {
    res.reason = FallbackReason::kUnknownTable;
    return res;
  }

  size_t max_rows = 0;
  for (const auto& tname : res.referenced_tables) {
    auto it = manifest.tables.find(tname);
    if (it == manifest.tables.end()) {
      res.reason = FallbackReason::kUnknownTable;
      return res;
    }
    const auto& snap = *it->second;
    // Guard 7 (Saboteur #3): WITHOUT ROWID tables are excluded from LTAP
    if (snap.schema.without_rowid) {
      res.reason = FallbackReason::kWithoutRowidTable;
      return res;
    }
    // Guard 7b: Tables with custom collations (NOCASE/RTRIM) fail-closed to SQLite
    if (snap.schema.has_custom_collation) {
      res.reason = FallbackReason::kCustomCollationUnsafe;
      return res;
    }
    // Guard 8 (3-Tier Dynamic Typing): Every column in referenced tables must pass static-type soundness
    for (size_t c = 0; c < snap.schema.columns.size(); ++c) {
      bool safe = false;
      snap.resolve_static_type(c, &safe);
      if (!safe) {
        res.reason = FallbackReason::kMixedColumnTypeUnsafe;
        return res;
      }
    }
    if (snap.total_live_rows > max_rows) max_rows = snap.total_live_rows;
  }

  // Guard 9: Cost-based threshold — tiny tables/point-lookups are faster in SQLite B-tree!
  bool is_analytical = contains_word(upper, "GROUP") || contains_word(upper, "JOIN") ||
                       contains_word(upper, "SUM") || contains_word(upper, "COUNT") ||
                       contains_word(upper, "AVG") || contains_word(upper, "MIN") ||
                       contains_word(upper, "MAX") || contains_word(upper, "OVER");
  res.is_aggregate_or_join = is_analytical;
  if (!is_analytical || max_rows < cfg_.min_rows_for_olap) {
    res.reason = FallbackReason::kBelowRowThreshold;
    return res;
  }

  res.decision = RouteDecision::kRouteToOlap;
  res.reason = FallbackReason::kNone;
  res.normalized_sql = rewrite_sqlite_semantics(trimmed, !cfg_.allow_like_ascii);
  return res;
}

std::string rewrite_sqlite_semantics(const std::string& sql, bool case_sensitive_like) {
  std::string out = sql;

  // 1. SQLite SUBSTR -> SUBSTRING
  out = std::regex_replace(out, std::regex(R"(\bSUBSTR\s*\()", std::regex::icase), "SUBSTRING(");

  // 2. SQLite ASCII case-insensitive LIKE -> ILIKE (fuzzer bug #3)
  if (!case_sensitive_like) {
    out = std::regex_replace(out, std::regex(R"(\bLIKE\b)", std::regex::icase), "ILIKE");
  }

  // 3. SQLite division-by-zero -> NULL via NULLIF(denom, 0) for parenthesized denominators (fuzzer bug #4)
  out = std::regex_replace(out, std::regex(R"(/\s*(\([^()]+\)))"), "/ NULLIF($1, 0)");

  // 4. SQLite NULL sort order: ASC -> ASC NULLS FIRST, DESC -> DESC NULLS LAST (fuzzer bugs #1 & #2)
  out = std::regex_replace(
      out,
      std::regex(R"(\bASC\b(?!\s+NULLS))", std::regex::icase),
      "ASC NULLS FIRST");
  out = std::regex_replace(
      out,
      std::regex(R"(\bDESC\b(?!\s+NULLS))", std::regex::icase),
      "DESC NULLS LAST");

  return out;
}

}  // namespace ltap
