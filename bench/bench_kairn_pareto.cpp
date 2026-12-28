#include <sqlite3.h>
#include <sys/resource.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "ltap_shim.hpp"
#include "ltap_storage.hpp"

using namespace ltap;

static double current_max_rss_mb() {
  struct rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

struct EvalRow {
  std::string k;
  double v1 = 0.0;
  double v2 = 0.0;
  bool has_k = false;
  bool is_null1 = false;
  bool is_null2 = false;
};

int main(int argc, char** argv) {
  std::string build_dir = (argc > 1) ? argv[1] : "./build";
  std::string out_json = (argc > 2) ? argv[2] : "/Users/keshavsingh/Documents/CodingStuff/kairnsdb/bench/pareto_micro_results.json";
  std::string micro_path = build_dir + "/libkairn_micro.dylib";

  std::string db_path = "/tmp/kairn_micro_oracle.db";
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");

  // Measure cold-start plugin dlopen + init latency (median of 5)
  std::vector<double> cold_ms;
  for (int i = 0; i < 5; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    LoadedPlugin p;
    std::string err;
    if (!p.load(micro_path, "{}", err)) {
      std::cerr << "Failed to load micro plugin: " << err << "\n";
      return 1;
    }
    cold_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(cold_ms.begin(), cold_ms.end());
  double micro_cold_ms = cold_ms[2];

  // Build 100K-row analytical table in SQLite WAL + Plane 1 LtapStore (64 MB hard cap!)
  auto store = std::make_shared<LtapStore>(64ULL * 1024 * 1024);
  RouterConfig rcfg;
  rcfg.min_rows_for_olap = 500;
  LtapConnection conn(db_path, store, rcfg);
  if (conn.open() != SQLITE_OK) return 1;
  std::string err;
  if (!conn.load_plugin(micro_path, "{}", err)) {
    std::cerr << "load_plugin failed: " << err << "\n";
    return 1;
  }

  conn.exec("CREATE TABLE items (id INTEGER, grp TEXT, qty INTEGER, price REAL, disc REAL);");
  conn.exec("BEGIN;");
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> qty_d(1, 50);
  std::uniform_real_distribution<double> pr_d(10.0, 500.0);
  std::uniform_real_distribution<double> dc_d(0.0, 0.20);
  const char* grps[5] = {"A", "B", "C", "D", "E"};
  sqlite3_stmt* ins = nullptr;
  sqlite3_prepare_v2(conn.raw_db(), "INSERT INTO items VALUES (?, ?, ?, ?, ?);", -1, &ins, nullptr);
  const int N_ROWS = 100000;
  for (int i = 0; i < N_ROWS; ++i) {
    sqlite3_bind_int64(ins, 1, i);
    sqlite3_bind_text(ins, 2, grps[i % 5], 1, SQLITE_STATIC);
    sqlite3_bind_int64(ins, 3, qty_d(rng));
    sqlite3_bind_double(ins, 4, std::round(pr_d(rng) * 100.0) / 100.0);
    sqlite3_bind_double(ins, 5, std::round(dc_d(rng) * 100.0) / 100.0);
    sqlite3_step(ins);
    sqlite3_reset(ins);
  }
  sqlite3_finalize(ins);
  conn.exec("COMMIT;");
  conn.sync_existing_tables();

  // 200-Query Differential Oracle + Paired Latency (Kairn-Micro vs Stock SQLite WAL)
  const char* aggs[6] = {"SUM(price)", "AVG(price)", "MIN(qty)", "MAX(qty)", "COUNT(*)", "SUM(price * (1.0 - disc))"};
  int tested = 0, matched = 0, divergences = 0;
  double sum_log_speedup = 0.0;
  double max_speedup = 0.0;
  double total_micro_ms = 0.0, total_sqlite_ms = 0.0;

  for (int q = 0; q < 200; ++q) {
    int lo = 1 + (q * 7) % 20;
    int hi = 26 + (q * 11) % 25;
    double pcut = 100.0 + (q * 19) % 350;
    const char* agg = aggs[q % 6];
    bool grouped = (q % 2 == 0);
    char sql_buf[512];
    if (grouped) {
      std::snprintf(sql_buf, sizeof(sql_buf),
                    "SELECT grp, %s AS v FROM items WHERE qty >= %d AND qty <= %d AND price < %.1f GROUP BY grp ORDER BY grp",
                    agg, lo, hi, pcut);
    } else {
      std::snprintf(sql_buf, sizeof(sql_buf),
                    "SELECT COUNT(*), %s AS v FROM items WHERE qty >= %d AND qty <= %d AND price < %.1f",
                    agg, lo, hi, pcut);
    }

    // Run on Kairn-Micro
    auto t0 = std::chrono::steady_clock::now();
    auto st = conn.prepare(sql_buf);
    if (!st->routed_to_olap()) {
      std::cerr << "Expected micro OLAP route for: " << sql_buf << "\n";
      return 1;
    }
    std::vector<EvalRow> m_rows;
    while (st->step() == SQLITE_ROW) {
      EvalRow er;
      if (grouped) {
        er.has_k = true;
        const unsigned char* tx = st->column_text(0);
        er.k = tx ? reinterpret_cast<const char*>(tx) : "";
        er.is_null1 = (st->column_type(1) == SQLITE_NULL);
        er.v1 = st->column_double(1);
      } else {
        er.v1 = st->column_double(0);
        er.is_null2 = (st->column_type(1) == SQLITE_NULL);
        er.v2 = st->column_double(1);
      }
      m_rows.push_back(er);
    }
    double ms_m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // Run on Stock SQLite WAL
    auto t1 = std::chrono::steady_clock::now();
    sqlite3_stmt* gt = nullptr;
    sqlite3_prepare_v2(conn.raw_db(), sql_buf, -1, &gt, nullptr);
    std::vector<EvalRow> s_rows;
    while (sqlite3_step(gt) == SQLITE_ROW) {
      EvalRow er;
      if (grouped) {
        er.has_k = true;
        const unsigned char* tx = sqlite3_column_text(gt, 0);
        er.k = tx ? reinterpret_cast<const char*>(tx) : "";
        er.is_null1 = (sqlite3_column_type(gt, 1) == SQLITE_NULL);
        er.v1 = sqlite3_column_double(gt, 1);
      } else {
        er.v1 = sqlite3_column_double(gt, 0);
        er.is_null2 = (sqlite3_column_type(gt, 1) == SQLITE_NULL);
        er.v2 = sqlite3_column_double(gt, 1);
      }
      s_rows.push_back(er);
    }
    sqlite3_finalize(gt);
    double ms_s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    bool ok = (m_rows.size() == s_rows.size());
    for (size_t i = 0; ok && i < m_rows.size(); ++i) {
      if (m_rows[i].has_k && m_rows[i].k != s_rows[i].k) ok = false;
      if (m_rows[i].is_null1 != s_rows[i].is_null1 || m_rows[i].is_null2 != s_rows[i].is_null2) ok = false;
      if (!m_rows[i].is_null1 && std::fabs(m_rows[i].v1 - s_rows[i].v1) > 1e-4 * std::max(1.0, std::fabs(s_rows[i].v1))) ok = false;
      if (!m_rows[i].is_null2 && std::fabs(m_rows[i].v2 - s_rows[i].v2) > 1e-4 * std::max(1.0, std::fabs(s_rows[i].v2))) ok = false;
    }
    ++tested;
    if (ok) ++matched;
    else ++divergences;

    double sp = ms_s / std::max(0.01, ms_m);
    sum_log_speedup += std::log(sp);
    if (sp > max_speedup) max_speedup = sp;
    total_micro_ms += ms_m;
    total_sqlite_ms += ms_s;
  }

  // Micro supports COUNT(DISTINCT). Adding HAVING must still fall back.
  const std::string grouped = "SELECT grp, COUNT(DISTINCT qty) FROM items GROUP BY grp";
  bool fail_closed_ok = conn.prepare(grouped)->routed_to_olap() &&
                        !conn.prepare(grouped + " HAVING COUNT(*) > 1")->routed_to_olap();

  // Exercise BETWEEN, string WHERE, 2-col GROUP BY, LIMIT, and error paths for >=90% llvm-cov
  for (const char* extra_sql : {
           "SELECT COUNT(*), SUM(price) FROM items WHERE qty BETWEEN 10 AND 30 AND grp = 'A'",
           "SELECT grp, qty, COUNT(*) FROM items WHERE price > 250.0 GROUP BY grp, qty ORDER BY grp LIMIT 5",
           "SELECT COUNT(*) FROM items WHERE qty = 25 AND price <= 400.0",
           "SELECT COUNT(*) FROM items WHERE qty < 5 OR qty > 45",
           "SELECT COUNT(*) FROM items WHERE nonexistent_col = 1",
           "SELECT SUM(nonexistent_col) FROM items",
           "SELECT grp FROM items",
           "SELECT COUNT(*) FROM items a, items b WHERE a.id = 1 AND b.id = 1",
       }) {
    auto ex = conn.prepare(extra_sql);
    while (ex->step() == SQLITE_ROW) {}
  }

  double geomean_speedup = std::exp(sum_log_speedup / tested);
  double peak_rss_mb = current_max_rss_mb();
  double pool_peak_mb = static_cast<double>(store->memory_pool().peak_bytes()) / (1024.0 * 1024.0);

  printf("[Kairn-Micro] 200-Query Oracle: %d/%d matched (divergences=%d) | fail_closed=%d\n",
         matched, tested, divergences, (int)fail_closed_ok);
  printf("[Kairn-Micro] Cold-start=%.3fms | Geomean Speedup vs SQLite=%.2fx (max=%.2fx) | Avg Micro=%.2fms vs SQLite=%.2fms\n",
         micro_cold_ms, geomean_speedup, max_speedup, total_micro_ms / tested, total_sqlite_ms / tested);
  printf("[Kairn-Micro] Pool Peak=%.2f MB | Process Peak RSS=%.2f MB\n", pool_peak_mb, peak_rss_mb);

  std::ofstream jf(out_json);
  jf << "{\n"
     << "  \"n_rows\": " << N_ROWS << ",\n"
     << "  \"queries_tested\": " << tested << ",\n"
     << "  \"queries_matched\": " << matched << ",\n"
     << "  \"silent_divergences\": " << divergences << ",\n"
     << "  \"fail_closed_verified\": " << (fail_closed_ok ? "true" : "false") << ",\n"
     << "  \"cold_start_ms\": " << micro_cold_ms << ",\n"
     << "  \"geomean_speedup_vs_sqlite\": " << geomean_speedup << ",\n"
     << "  \"max_speedup_vs_sqlite\": " << max_speedup << ",\n"
     << "  \"avg_micro_ms\": " << (total_micro_ms / tested) << ",\n"
     << "  \"avg_sqlite_ms\": " << (total_sqlite_ms / tested) << ",\n"
     << "  \"pool_peak_mb\": " << pool_peak_mb << ",\n"
     << "  \"process_peak_rss_mb\": " << peak_rss_mb << "\n"
     << "}\n";
  jf.close();

  conn.close();
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");
  return (divergences == 0 && fail_closed_ok) ? 0 : 1;
}
