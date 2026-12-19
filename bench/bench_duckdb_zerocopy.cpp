#include <sqlite3.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ltap_shim.hpp"
#include "ltap_storage.hpp"

using namespace ltap;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #cond);     \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

struct QuerySpec {
  const char* name;
  const char* sql;
};

static double run_query_median(LtapConnection& conn, const char* sql, int iters,
                               int64_t& out_rows, double& out_val0) {
  std::vector<double> times;
  times.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    auto st = conn.prepare(sql);
    CHECK(st != nullptr);
    CHECK(st->routed_to_olap());
    int64_t rows = 0;
    double v0 = 0.0;
    while (st->step() == SQLITE_ROW) {
      if (rows == 0) v0 = st->column_double(0);
      ++rows;
    }
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
    times.push_back(ms);
    out_rows = rows;
    out_val0 = v0;
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

int main(int argc, char** argv) {
  std::string plugin_path = (argc > 1)
      ? argv[1]
      : "/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/build/libltap_duckdb.dylib";
  std::string out_json = (argc > 2)
      ? argv[2]
      : "/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/duckdb_zerocopy_results.json";

  const int64_t kRows = 500'000;
  std::string db_path = "/tmp/kairn_duckdb_zc_bench.db";
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");

  {
    sqlite3* db = nullptr;
    CHECK(sqlite3_open(db_path.c_str(), &db) == SQLITE_OK);
    CHECK(sqlite3_exec(db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;", nullptr, nullptr, nullptr) == SQLITE_OK);
    CHECK(sqlite3_exec(db,
        "CREATE TABLE items (id INTEGER PRIMARY KEY, cat INTEGER, price REAL, qty INTEGER, tag TEXT) STRICT;",
        nullptr, nullptr, nullptr) == SQLITE_OK);
    CHECK(sqlite3_exec(db, "BEGIN;", nullptr, nullptr, nullptr) == SQLITE_OK);
    sqlite3_stmt* ins = nullptr;
    CHECK(sqlite3_prepare_v2(db, "INSERT INTO items VALUES (?, ?, ?, ?, ?);", -1, &ins, nullptr) == SQLITE_OK);
    for (int64_t i = 1; i <= kRows; ++i) {
      sqlite3_bind_int64(ins, 1, i);
      sqlite3_bind_int64(ins, 2, i % 64);
      sqlite3_bind_double(ins, 3, 10.0 + static_cast<double>(i % 500) * 0.25);
      sqlite3_bind_int64(ins, 4, 1 + (i % 20));
      char tag[16];
      std::snprintf(tag, sizeof(tag), "tag_%02lld", static_cast<long long>(i % 32));
      sqlite3_bind_text(ins, 5, tag, -1, SQLITE_TRANSIENT);
      CHECK(sqlite3_step(ins) == SQLITE_DONE);
      sqlite3_reset(ins);
    }
    sqlite3_finalize(ins);
    CHECK(sqlite3_exec(db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK);
    sqlite3_close(db);
  }

  std::vector<QuerySpec> queries = {
      {"count_star", "SELECT COUNT(*) FROM items"},
      {"filtered_sum", "SELECT SUM(price * qty) FROM items WHERE cat < 16 AND qty <= 10"},
      {"groupby_64", "SELECT cat, SUM(price), COUNT(*) FROM items GROUP BY cat ORDER BY cat"},
      {"text_groupby", "SELECT tag, AVG(price), COUNT(*) FROM items GROUP BY tag ORDER BY tag"},
  };

  auto run_mode = [&](bool use_appender, std::vector<double>& out_ms,
                      std::vector<int64_t>& out_rows, std::vector<double>& out_vals) {
    setenv("KAIRN_DUCKDB_USE_APPENDER", use_appender ? "1" : "0", 1);
    auto store = std::make_shared<LtapStore>(512ULL * 1024 * 1024);
    RouterConfig rcfg;
    LtapConnection conn(db_path, store, rcfg);
    CHECK(conn.open() == SQLITE_OK);
    CHECK(conn.sync_existing_tables() == SQLITE_OK);
    std::string err;
    if (!conn.load_plugin(plugin_path, "{}", err)) {
      fprintf(stderr, "load_plugin failed: %s\n", err.c_str());
      std::exit(1);
    }
    out_ms.clear();
    out_rows.clear();
    out_vals.clear();
    for (const auto& q : queries) {
      int64_t r = 0;
      double v = 0.0;
      (void)run_query_median(conn, q.sql, 1, r, v);
      double ms = run_query_median(conn, q.sql, 5, r, v);
      out_ms.push_back(ms);
      out_rows.push_back(r);
      out_vals.push_back(v);
    }
    conn.close();
  };

  std::vector<double> app_ms, zc_ms, app_vals, zc_vals;
  std::vector<int64_t> app_rows, zc_rows;
  run_mode(/*use_appender=*/true, app_ms, app_rows, app_vals);
  run_mode(/*use_appender=*/false, zc_ms, zc_rows, zc_vals);

  std::ofstream jf(out_json);
  jf << "{\n  \"rows\": " << kRows << ",\n  \"queries\": [\n";
  double geo_prod = 1.0;
  for (size_t i = 0; i < queries.size(); ++i) {
    CHECK(app_rows[i] == zc_rows[i]);
    CHECK(std::fabs(app_vals[i] - zc_vals[i]) < 1e-3);
    double sp = app_ms[i] / zc_ms[i];
    geo_prod *= sp;
    printf("DuckDB A/B %-14s | Appender=%7.2fms | ZeroCopyScan=%6.2fms | Speedup=%5.2fx | Match=OK\n",
           queries[i].name, app_ms[i], zc_ms[i], sp);
    jf << "    {\"query\": \"" << queries[i].name
       << "\", \"appender_ms\": " << app_ms[i]
       << ", \"zerocopy_ms\": " << zc_ms[i]
       << ", \"speedup\": " << sp
       << ", \"rows\": " << zc_rows[i] << ", \"exact_match\": true}"
       << (i + 1 < queries.size() ? "," : "") << "\n";
  }
  double geomean = std::pow(geo_prod, 1.0 / static_cast<double>(queries.size()));
  printf("DuckDB Zero-Copy Replacement Scan Geomean Speedup vs Appender: %.2fx\n", geomean);
  jf << "  ],\n  \"geomean_speedup\": " << geomean << "\n}\n";
  jf.close();

  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");
  return 0;
}
