#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "ltap_shim.hpp"

using Row = std::tuple<std::string, std::string, int64_t, int64_t, int64_t, int64_t>;

static const char* kQuery =
    "SELECT origin, dest, "
    "count(*) AS scheduled, "
    "count(arr_delay) AS observed, "
    "count(DISTINCT tailnum) AS aircraft, "
    "sum(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS late "
    "FROM flights "
    "GROUP BY origin, dest "
    "ORDER BY scheduled DESC, origin, dest;";

static std::vector<Row> fetch_all(ltap::LtapStmt& stmt) {
  std::vector<Row> rows;
  rows.reserve(256);
  while (stmt.step() == SQLITE_ROW) {
    const unsigned char* o = stmt.column_text(0);
    const unsigned char* d = stmt.column_text(1);
    rows.emplace_back(
        o ? reinterpret_cast<const char*>(o) : "",
        d ? reinterpret_cast<const char*>(d) : "",
        stmt.column_int64(2),
        stmt.column_int64(3),
        stmt.column_int64(4),
        stmt.column_int64(5));
  }
  return rows;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: bench_nycflights13_native <db_path>\n";
    return 1;
  }
  std::string db_path = argv[1];

  // Reference via stock SQLite C API
  sqlite3* ref_db = nullptr;
  if (sqlite3_open(db_path.c_str(), &ref_db) != SQLITE_OK) {
    std::cerr << "Failed to open ref db\n";
    return 1;
  }
  std::vector<Row> ref_rows;
  {
    sqlite3_stmt* st = nullptr;
    sqlite3_prepare_v2(ref_db, kQuery, -1, &st, nullptr);
    while (sqlite3_step(st) == SQLITE_ROW) {
      const unsigned char* o = sqlite3_column_text(st, 0);
      const unsigned char* d = sqlite3_column_text(st, 1);
      ref_rows.emplace_back(
          o ? reinterpret_cast<const char*>(o) : "",
          d ? reinterpret_cast<const char*>(d) : "",
          sqlite3_column_int64(st, 2),
          sqlite3_column_int64(st, 3),
          sqlite3_column_int64(st, 4),
          sqlite3_column_int64(st, 5));
    }
    sqlite3_finalize(st);
  }
  sqlite3_close(ref_db);

  if (ref_rows.size() != 224) {
    std::cerr << "Expected 224 ref rows, got " << ref_rows.size() << "\n";
    return 1;
  }

  // Sync Plane 1 once and share across all 3 native plugins
  auto store = std::make_shared<ltap::LtapStore>();
  ltap::RouterConfig rcfg;
  ltap::LtapConnection base_conn(db_path, store, rcfg);
  if (base_conn.open() != SQLITE_OK) {
    std::cerr << "LtapConnection open failed\n";
    return 1;
  }
  auto ts0 = std::chrono::steady_clock::now();
  base_conn.sync_existing_tables();
  double sync_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - ts0)
                       .count();
  std::printf("Native Plane-1 initial sync   : %7.2f ms (336,776 rows)\n", sync_ms);

  struct PluginSpec {
    std::string key;
    std::string label;
    std::string dylib;
  };
  std::vector<PluginSpec> plugins = {
      {"kairnsdb_native_micro_simd", "KairnsDB Native (Kairn-Micro) ", "build/libkairn_micro.dylib"},
      {"kairnsdb_native_datafusion", "KairnsDB Native (DataFusion)  ", "plugins/datafusion/target/release/libltap_datafusion.dylib"},
      {"kairnsdb_native_duckdb", "KairnsDB Native (DuckDB ZC)   ", "build/libltap_duckdb.dylib"},
  };

  std::string json = "{";
  bool first_json = true;

  for (const auto& ps : plugins) {
    ltap::LtapConnection conn(db_path, store, rcfg);
    if (conn.open() != SQLITE_OK) continue;
    std::string err;
    if (!conn.load_plugin(ps.dylib, "{}", err)) {
      std::cerr << "Skipping " << ps.label << ": " << err << "\n";
      continue;
    }

    auto stmt = conn.prepare(kQuery);
    if (stmt->prepare() != SQLITE_OK) {
      std::cerr << ps.label << " prepare failed\n";
      continue;
    }

    bool routed = stmt->routed_to_olap();
    std::vector<Row> last_rows;
    // 2 warmups
    for (int w = 0; w < 2; ++w) {
      stmt->reset();
      last_rows = fetch_all(*stmt);
    }
    if (last_rows != ref_rows) {
      std::cerr << "MISMATCH on " << ps.label << "! got " << last_rows.size()
                << " rows; row0=(" << (last_rows.empty() ? "" : std::get<0>(last_rows[0])) << ","
                << (last_rows.empty() ? "" : std::get<1>(last_rows[0])) << ","
                << (last_rows.empty() ? -1 : std::get<2>(last_rows[0])) << ","
                << (last_rows.empty() ? -1 : std::get<3>(last_rows[0])) << ","
                << (last_rows.empty() ? -1 : std::get<4>(last_rows[0])) << ","
                << (last_rows.empty() ? -1 : std::get<5>(last_rows[0])) << ")\n";
      return 2;
    }

    std::vector<double> runs;
    for (int i = 0; i < 7; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      stmt->reset();
      auto rows = fetch_all(*stmt);
      double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
      if (rows.size() != 224) return 3;
      runs.push_back(ms);
    }
    double med = median(runs);
    std::printf("%s: %7.2f ms  (routed_olap=%d, exact 224-row match)\n",
                ps.label.c_str(), med, routed ? 1 : 0);

    if (!first_json) json += ",";
    first_json = false;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "\"%s\":{\"median_ms\":%.3f,\"routed_to_plane2\":%s,\"plane1_sync_ms\":%.2f}",
                  ps.key.c_str(), med, routed ? "true" : "false", sync_ms);
    json += buf;
  }
  json += "}";
  std::cout << "JSON:" << json << "\n";
  return 0;
}
