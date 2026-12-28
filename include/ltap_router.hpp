#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "ltap_storage.hpp"
#include "sqlite_olap_plugin.h"

namespace ltap {

enum class RouteDecision : uint8_t {
  kRouteToOlap = 0,
  kFallbackToSqlite = 1,
};

enum class FallbackReason : uint8_t {
  kNone = 0,
  kNotSelect = 1,
  kDirtyOpenTransaction = 2,
  kExternalWriterDetected = 3,
  kUnknownTable = 4,
  kWithoutRowidTable = 5,
  kBelowRowThreshold = 6,
  kMixedColumnTypeUnsafe = 7,
  kUnsupportedSqlConstruct = 8,
  kBareGroupByColumn = 9,
  kBindTypeDrift = 10,
  kBackendLacksCapability = 11,
  kSqliteIndexFastPath = 12,
  kCustomCollationUnsafe = 13,
  kStaleSnapshot = 14,
  kTempSchema = 15,
};

struct RouteResult {
  RouteDecision decision = RouteDecision::kFallbackToSqlite;
  FallbackReason reason = FallbackReason::kNone;
  std::vector<std::string> referenced_tables;
  bool is_aggregate_or_join = false;
  std::string normalized_sql;
};

struct RouterConfig {
  size_t min_rows_for_olap = 1000;  // Configurable; empirically calibrated (E12 tiny queries stay in SQLite)
  bool allow_like_ascii = true;
  bool strict_ryow = false;         // PRAGMA ltap_sync='strict'
  bool enable_eqp_index_guard = true;  // Keep SQLite B-tree SEARCH fast-paths on SQLite (0 index regressions)
};

// Classifies SQLite SQL statements and enforces all 10 adversarial safety/semantic guardrails
// before dispatching to Plane 2 (Substrait / OlapEngineVTable).
class QueryRouter {
 public:
  explicit QueryRouter(RouterConfig cfg = {}) : cfg_(cfg) {}

  RouteResult route(const std::string& sql,
                    const Manifest& manifest,
                    bool in_dirty_transaction,
                    bool external_writer_detected,
                    uint64_t backend_capabilities) const;

  const RouterConfig& config() const { return cfg_; }
  void set_config(RouterConfig cfg) { cfg_ = cfg; }

 private:
  RouterConfig cfg_;
};

const char* fallback_reason_str(FallbackReason r);

// Lowers SQLite SQL semantics (urn:sqlite:semantics:v1) into Substrait/SQL-safe form:
//  1. Explicit NULLS FIRST on ASC / NULLS LAST on DESC (matches SQLite NULL sort order)
//  2. ASCII case-insensitive LIKE -> ILIKE (when case_sensitive_like is false)
//  3. Safe division by zero -> NULL via NULLIF(denom, 0)
//  4. SUBSTR( -> SUBSTRING(
std::string rewrite_sqlite_semantics(const std::string& sql, bool case_sensitive_like = false);

}  // namespace ltap
