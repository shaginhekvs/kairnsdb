#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ltap_allocator.hpp"
#include "ltap_router.hpp"
#include "ltap_shim.hpp"
#include "ltap_storage.hpp"

extern "C" int ltap_metal_benchmark_filter_agg(
    const float* price, const float* disc, const float* qty, size_t n,
    float qty_upper, float disc_lo, float disc_hi, int force_mode,
    double* out_sum, uint64_t* out_cnt, double* out_ms, int* out_used_metal,
    int* out_zero_copy);

using namespace ltap;

static int g_pass = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond    \
                << std::endl;                                                \
      std::exit(1);                                                          \
    }                                                                        \
    ++g_pass;                                                                \
  } while (0)

// Set LTAP_DATAFUSION_PLUGIN to exercise the optional Rust build.
static std::string datafusion_plugin() {
  auto* path = std::getenv("LTAP_DATAFUSION_PLUGIN");
  if (path) {
    CHECK(std::filesystem::is_regular_file(path));
    return path;
  }
  const char* release = "plugins/datafusion/target/release/libltap_datafusion.dylib";
  if (std::filesystem::exists(release)) return release;
  return "plugins/datafusion/target/release-lite/libltap_datafusion.dylib";
}

static std::vector<std::string> test_plugins(const std::string& build_dir) {
  std::vector<std::string> paths{build_dir + "/libkairn_micro.dylib",
                                 build_dir + "/libltap_duckdb.dylib"};
  auto df = datafusion_plugin();
  if (std::filesystem::exists(df)) paths.push_back(df);
  return paths;
}

static std::string temporary_db_path() {
  uint64_t nonce;
  sqlite3_randomness(sizeof(nonce), &nonce);
  return (std::filesystem::temp_directory_path() /
          ("ltap-writes-" + std::to_string(nonce) + ".db")).string();
}

// An unavailable runtime API should exercise SQLite fallback. A missing WAL
// update on a build with all four symbols is a regression.
static bool has_preupdate_api() {
  return dlsym(RTLD_DEFAULT, "sqlite3_preupdate_hook") &&
         dlsym(RTLD_DEFAULT, "sqlite3_preupdate_count") &&
         dlsym(RTLD_DEFAULT, "sqlite3_preupdate_new") &&
         dlsym(RTLD_DEFAULT, "sqlite3_preupdate_blobwrite");
}

void test_memory_pool_and_bump_arena() {
  // Test hard cap, 16 KB UMA page alignment, O(1) reset, and spill signal
  MemoryPool pool(64 * 1024);  // 64 KB hard cap
  void* p1 = pool.allocate_aligned(1024, kPageAlign);
  CHECK(p1 != nullptr);
  CHECK((reinterpret_cast<uintptr_t>(p1) % kPageAlign) == 0);
  CHECK(pool.used_bytes() == kPageAlign);
  CHECK(!pool.should_spill());

  void* p2 = pool.allocate_aligned(48 * 1024, kPageAlign);
  CHECK(p2 != nullptr);
  CHECK(pool.should_spill());  // 64 KB >= 85% of 64 KB

  // Exceeding hard limit must return nullptr and increment oom_rejections
  void* p3 = pool.allocate_aligned(16 * 1024, kPageAlign);
  CHECK(p3 == nullptr);
  CHECK(pool.oom_rejections() == 1);

  pool.deallocate_aligned(p1, 1024, kPageAlign);
  pool.deallocate_aligned(p2, 48 * 1024, kPageAlign);
  CHECK(pool.used_bytes() == 0);

  // Tier 1 BumpArena O(1) reset
  MemoryPool arena_pool(16 * 1024 * 1024);
  BumpArena arena(arena_pool, 64 * 1024);
  for (int i = 0; i < 1000; ++i) {
    void* x = arena.allocate(128, 64);
    CHECK(x != nullptr);
    CHECK((reinterpret_cast<uintptr_t>(x) % 64) == 0);
  }
  CHECK(arena.slab_count() >= 2);
  size_t slabs_before = arena.slab_count();
  arena.reset();
  CHECK(arena.total_allocated() == 0);
  void* reused = arena.allocate(256, 64);
  CHECK(reused != nullptr);
  CHECK(arena.slab_count() == slabs_before);  // Reused warm slab!
  arena.release_all();
  CHECK(arena_pool.used_bytes() == 0);
}

void test_epoch_based_reclamation() {
  EpochManager ebr;
  std::atomic<int> freed{0};
  {
    EpochManager::ReadGuard g(ebr);  // Pins epoch 1
    ebr.advance_epoch();             // Global -> 2
    ebr.retire([&]() { freed.fetch_add(1); });
    ebr.advance_epoch();             // Global -> 3
    // Must NOT reclaim while reader holds epoch 1!
    CHECK(ebr.try_reclaim() == 0);
    CHECK(freed.load() == 0);
  }
  // The last guard releases pending work even with no subsequent publication.
  CHECK(ebr.try_reclaim() == 0);
  CHECK(freed.load() == 1);
  CHECK(ebr.reclaimed_total() == 1);
}

void test_bitpacking_roundtrip() {
  std::vector<int64_t> src(4096);
  for (size_t i = 0; i < src.size(); ++i) src[i] = 1000000 + static_cast<int64_t>(i % 251);
  int64_t base = 0;
  uint8_t bw = 0;
  size_t bytes = bitpack_encode_i64(src.data(), src.size(), base, bw, nullptr);
  CHECK(bw == 8);  // 0..250 fits in 8 bits -> 8x compression over int64!
  CHECK(bytes == 4096);
  std::vector<uint8_t> packed(bytes);
  bitpack_encode_i64(src.data(), src.size(), base, bw, packed.data());
  std::vector<int64_t> decoded(src.size(), 0);
  bitpack_decode_i64(packed.data(), src.size(), base, bw, decoded.data());
  for (size_t i = 0; i < src.size(); ++i) CHECK(decoded[i] == src[i]);

  // Constant column (bw == 0)
  std::vector<int64_t> constant(100, 42);
  size_t cbytes = bitpack_encode_i64(constant.data(), constant.size(), base, bw, nullptr);
  CHECK(bw == 0 && cbytes == 0 && base == 42);
  std::vector<int64_t> cdec(100, 0);
  bitpack_decode_i64(nullptr, 100, base, bw, cdec.data());
  for (auto v : cdec) CHECK(v == 42);
}

void test_three_tier_type_guard_and_router() {
  auto store = std::make_shared<LtapStore>();
  TableSchema ts;
  ts.name = "orders";
  ts.is_strict = false;
  ts.columns = {{"id", ValueType::kInt64}, {"amt", ValueType::kDouble}, {"tag", ValueType::kText}};
  store->register_table(ts);

  // Ingest 2,000 homogeneous rows -> safe for OLAP
  std::vector<int64_t> rids(2000);
  std::vector<std::vector<RowValue>> rows(2000);
  for (int i = 0; i < 2000; ++i) {
    rids[i] = i + 1;
    rows[i] = {RowValue::make_int(i), RowValue::make_double(i * 1.5), RowValue::make_text("OK")};
  }
  store->ingest_initial_rows("orders", rids, rows, 1);

  QueryRouter router(RouterConfig{1000, true, false});
  auto m = store->current_manifest();

  // 1. Valid analytical query routes to OLAP
  auto r1 = router.route("SELECT tag, SUM(amt) FROM orders GROUP BY tag", *m, false, false,
                         LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r1.decision == RouteDecision::kRouteToOlap);

  // 2. Non-SELECT routes to SQLite
  auto r2 = router.route("INSERT INTO orders VALUES (1, 2.0, 'a')", *m, false, false,
                         LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r2.decision == RouteDecision::kFallbackToSqlite && r2.reason == FallbackReason::kNotSelect);

  // 3. Dirty open transaction routes to SQLite (Saboteur #7)
  auto r3 = router.route("SELECT SUM(amt) FROM orders", *m, true, false, LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r3.decision == RouteDecision::kFallbackToSqlite &&
        r3.reason == FallbackReason::kDirtyOpenTransaction);

  // 4. External multi-process writer detected -> fail-closed (Saboteur #3)
  auto r4 = router.route("SELECT SUM(amt) FROM orders", *m, false, true, LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r4.decision == RouteDecision::kFallbackToSqlite &&
        r4.reason == FallbackReason::kExternalWriterDetected);

  // 5. Unsupported SQLite construct (RECURSIVE, TOTAL()) -> fail-closed
  auto r5 = router.route("WITH RECURSIVE cnt(x) AS (SELECT 1) SELECT SUM(x) FROM orders", *m,
                         false, false, LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r5.decision == RouteDecision::kFallbackToSqlite &&
        r5.reason == FallbackReason::kUnsupportedSqlConstruct);

  // 6. Mid-flight mixed-type write (TEXT into INT column `id`) -> instant fail-closed!
  CommittedBatch poison;
  RowDelta d;
  d.table_name = "orders";
  d.op = DeltaOp::kInsert;
  d.new_rowid = 99999;
  d.new_values = {RowValue::make_text("CORRUPT_INT"), RowValue::make_double(1.0), RowValue::make_text("X")};
  poison.deltas.push_back(d);
  uint64_t lsn = store->enqueue_committed_batch(poison);
  CHECK(store->wait_for_lsn(lsn, 2000));

  auto m2 = store->current_manifest();
  auto r6 = router.route("SELECT SUM(amt) FROM orders", *m2, false, false, LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r6.decision == RouteDecision::kFallbackToSqlite &&
        r6.reason == FallbackReason::kMixedColumnTypeUnsafe);

  // 7. NaN normalization to NULL (Saboteur #10)
  RowValue nan_v = RowValue::make_double(NAN);
  CHECK(nan_v.type == ValueType::kNull);
  CHECK(RowValue::make_double(-0.0).f64 == 0.0);
  CHECK(RowValue::make_blob("abc").storage_class_bit() == LTAP_TYPE_BLOB);

  // 8. Exercise STRICT table, WITHOUT ROWID guard, INT+REAL < 2^53 promotion, and compaction + deletes
  TableSchema strict_ts;
  strict_ts.name = "metrics";
  strict_ts.is_strict = true;
  strict_ts.columns = {{"k", ValueType::kInt64, true}, {"v", ValueType::kDouble, true}, {"b", ValueType::kBlob, true}};
  store->register_table(strict_ts);
  std::vector<int64_t> mrids(1200);
  std::vector<std::vector<RowValue>> mrows(1200);
  for (int i = 0; i < 1200; ++i) {
    mrids[i] = i + 1;
    mrows[i] = {RowValue::make_int(i), (i % 2 == 0) ? RowValue::make_int(i) : RowValue::make_double(i + 0.5),
                (i % 10 == 0) ? RowValue::make_null() : RowValue::make_blob("bb")};
  }
  store->ingest_initial_rows("metrics", mrids, mrows, 10);

  // Apply UPDATE + DELETE deltas via MPSC applier, then compact L0 -> L1
  CommittedBatch upd;
  upd.deltas.push_back(RowDelta{"metrics", 1, 1, DeltaOp::kDelete, {}, 1});
  upd.deltas.push_back(RowDelta{"metrics", 2, 2, DeltaOp::kUpdate,
                                {RowValue::make_int(2), RowValue::make_double(99.5), RowValue::make_blob("cc")}, 1});
  uint64_t ulsn = store->enqueue_committed_batch(upd);
  CHECK(store->wait_for_lsn(ulsn, 2000));
  store->compact_now("metrics");
  CHECK(store->current_manifest()->tables.at("metrics")->total_live_rows == 1199);

  // WITHOUT ROWID table must fail-closed
  TableSchema wr_ts;
  wr_ts.name = "kv_wr";
  wr_ts.without_rowid = true;
  wr_ts.columns = {{"k", ValueType::kInt64}};
  store->register_table(wr_ts);
  auto r_wr = router.route("SELECT COUNT(*) FROM kv_wr", *store->current_manifest(), false, false,
                           LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r_wr.decision == RouteDecision::kFallbackToSqlite &&
        r_wr.reason == FallbackReason::kWithoutRowidTable);

  // Backend lacks capability & unknown table & below threshold
  auto r_cap = router.route("SELECT COUNT(*) FROM metrics", *store->current_manifest(), false, false, 0);
  CHECK(r_cap.reason == FallbackReason::kBackendLacksCapability);
  auto r_unk = router.route("SELECT COUNT(*) FROM ghost_tbl", *store->current_manifest(), false, false,
                            LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r_unk.reason == FallbackReason::kUnknownTable);
  auto r_pt = router.route("SELECT k FROM metrics WHERE k = 1", *store->current_manifest(), false, false,
                           LTAP_CAP_SUBSTRAIT_V1);
  CHECK(r_pt.reason == FallbackReason::kBelowRowThreshold);

  // Exercise fallback_reason_str & OLTP backpressure telemetry
  for (int r = 0; r <= static_cast<int>(FallbackReason::kBackendLacksCapability); ++r) {
    CHECK(std::strlen(fallback_reason_str(static_cast<FallbackReason>(r))) > 0);
  }
  store->record_oltp_latency_us(100);
  store->record_oltp_latency_us(100);
  CHECK(store->is_oltp_under_pressure());
  store->mark_durable_lsn(ulsn);
  CHECK(store->durable_lsn() == ulsn);
}

void test_savepoint_and_rollback_stack() {
  TxnDeltaBuffer buf;
  buf.begin_statement();
  RowDelta d1{"t", 0, 1, DeltaOp::kInsert, {RowValue::make_int(10)}, 0};
  buf.push_delta(d1);
  buf.push_savepoint("S1");
  buf.begin_statement();
  RowDelta d2{"t", 0, 2, DeltaOp::kInsert, {RowValue::make_int(20)}, 0};
  buf.push_delta(d2);
  CHECK(buf.staged.size() == 2);

  // ROLLBACK TO S1 must discard d2 (Saboteur #1!)
  buf.rollback_to_savepoint("S1");
  CHECK(buf.staged.size() == 1);
  CHECK(buf.staged[0].new_rowid == 1);

  // Statement-level rollback (e.g., ON CONFLICT ABORT) discards only failed stmt
  buf.begin_statement();
  RowDelta d3{"t", 0, 3, DeltaOp::kInsert, {RowValue::make_int(30)}, 0};
  buf.push_delta(d3);
  buf.rollback_current_statement();
  CHECK(buf.staged.size() == 1);
  buf.release_savepoint("S1");
  CHECK(buf.savepoints.empty());
}

void test_end_to_end_plugin_swap(const std::string& plugin_path, const std::string& label) {
  std::string db_path = "/tmp/test_ltap_" + label + ".db";
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");

  auto store = std::make_shared<LtapStore>();
  RouterConfig cfg;
  cfg.min_rows_for_olap = 500;
  LtapConnection conn(db_path, store, cfg);
  CHECK(conn.open() == SQLITE_OK);

  std::string err;
  CHECK(conn.load_plugin(plugin_path, "{}", err));
  std::cout << "[plugin] Loaded " << conn.plugin()->caps.engine_name << " from " << plugin_path << "\n";

  CHECK(conn.exec("CREATE TABLE sales (id INTEGER, grp TEXT, amt REAL);") == SQLITE_OK);
  CHECK(conn.exec("BEGIN;") == SQLITE_OK);
  for (int i = 0; i < 2000; ++i) {
    std::string grp = (i % 4 == 0) ? "A" : ((i % 4 == 1) ? "B" : ((i % 4 == 2) ? "C" : "D"));
    std::string sql = "INSERT INTO sales VALUES (" + std::to_string(i) + ", '" + grp + "', " +
                      std::to_string(i * 0.5) + ");";
    CHECK(conn.exec(sql) == SQLITE_OK);
  }
  CHECK(conn.exec("COMMIT;") == SQLITE_OK);
  CHECK(conn.sync_existing_tables() == SQLITE_OK);

  // Differential check: run identical GROUP BY query via OLAP plugin vs Stock SQLite!
  std::string q = "SELECT grp, COUNT(*) AS cnt, SUM(amt) AS total FROM sales GROUP BY grp ORDER BY grp";
  auto st = conn.prepare(q);
  CHECK(st->routed_to_olap());

  std::vector<std::tuple<std::string, int64_t, double>> olap_rows;
  while (st->step() == SQLITE_ROW) {
    const unsigned char* g = st->column_text(0);
    int gbytes = st->column_bytes(0);
    CHECK(g != nullptr && gbytes == 1 && g[1] == '\0');  // Saboteur #9: NUL-terminated!
    olap_rows.emplace_back(reinterpret_cast<const char*>(g), st->column_int64(1), st->column_double(2));
  }
  CHECK(olap_rows.size() == 4);

  // Stock SQLite ground truth
  sqlite3_stmt* gt = nullptr;
  CHECK(sqlite3_prepare_v2(conn.raw_db(), q.c_str(), -1, &gt, nullptr) == SQLITE_OK);
  size_t idx = 0;
  while (sqlite3_step(gt) == SQLITE_ROW) {
    std::string g(reinterpret_cast<const char*>(sqlite3_column_text(gt, 0)));
    int64_t c = sqlite3_column_int64(gt, 1);
    double s = sqlite3_column_double(gt, 2);
    CHECK(std::get<0>(olap_rows[idx]) == g);
    CHECK(std::get<1>(olap_rows[idx]) == c);
    CHECK(std::fabs(std::get<2>(olap_rows[idx]) - s) < 1e-6);
    ++idx;
  }
  sqlite3_finalize(gt);
  CHECK(idx == 4);

  // Saboteur #8: reset + bind type drift must fall back to SQLite cleanly
  CHECK(st->reset() == SQLITE_OK);
  CHECK(st->bind_int64(1, 1) == SQLITE_OK);
  CHECK(st->bind_text(1, "drift") == SQLITE_OK);
  CHECK(st->step() == SQLITE_ROW);
  CHECK(!st->routed_to_olap() && st->fallback_reason() == FallbackReason::kBindTypeDrift);
  st.reset();  // Finalize open SQLite reader before VACUUM

  // Saboteur #3: VACUUM invalidates stale segments
  CHECK(conn.exec("VACUUM;") == SQLITE_OK);
  CHECK(store->current_manifest()->tables.empty());
  CHECK(conn.checkpoint_bounded() == SQLITE_OK);

  // Fuzzer Regression Tests: SQLite semantic lowering (NULLS FIRST/LAST, ASCII LIKE->ILIKE, div/0, SUBSTR)
  {
    std::string r_asc = rewrite_sqlite_semantics("SELECT k FROM t ORDER BY v ASC, k ASC");
    CHECK(r_asc.find("ASC NULLS FIRST") != std::string::npos);
    std::string r_desc = rewrite_sqlite_semantics("SELECT k FROM t ORDER BY v DESC");
    CHECK(r_desc.find("DESC NULLS LAST") != std::string::npos);
    std::string r_like = rewrite_sqlite_semantics("SELECT * FROM t WHERE s LIKE 'auto%'", false);
    CHECK(r_like.find("ILIKE") != std::string::npos);
    std::string r_like_cs = rewrite_sqlite_semantics("SELECT * FROM t WHERE s LIKE 'auto%'", true);
    CHECK(r_like_cs.find("ILIKE") == std::string::npos);
    std::string r_div = rewrite_sqlite_semantics("SELECT a / (b - b) FROM t");
    CHECK(r_div.find("NULLIF((b - b), 0)") != std::string::npos);
    std::string r_sub = rewrite_sqlite_semantics("SELECT SUBSTR(s, 1, 3) FROM t");
    CHECK(r_sub.find("SUBSTRING(") != std::string::npos);
  }

  // Exercise LtapConnection savepoint exec interception, bind_double/bind_null, column_count, and interrupt
  CHECK(conn.exec("BEGIN;") == SQLITE_OK);
  CHECK(conn.exec("SAVEPOINT sp_a;") == SQLITE_OK);
  CHECK(conn.exec("INSERT INTO sales VALUES (9001, 'Z', 1.25);") == SQLITE_OK);
  CHECK(conn.exec("ROLLBACK TO sp_a;") == SQLITE_OK);
  CHECK(conn.exec("RELEASE sp_a;") == SQLITE_OK);
  CHECK(conn.exec("COMMIT;") == SQLITE_OK);
  {
    auto bst = conn.prepare("SELECT id, amt FROM sales WHERE amt > ? AND grp IS NOT ?");
    CHECK(!bst->routed_to_olap());
    CHECK(bst->bind_double(1, 100.0) == SQLITE_OK);
    CHECK(bst->bind_null(2) == SQLITE_OK);
    CHECK(bst->column_count() == 2);
    CHECK(bst->step() == SQLITE_ROW);
    CHECK(bst->column_type(0) == SQLITE_INTEGER);
    CHECK(bst->column_int64(0) >= 0);
    CHECK(bst->column_double(1) > 100.0);
    bst->reset();
  }
  conn.interrupt();

  conn.close();
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");
}

void test_metal_uma_zero_copy_vs_neon_simd() {
  MemoryPool pool(512 * 1024 * 1024);
  const size_t n = 4'000'000;
  auto* price = static_cast<float*>(pool.allocate_aligned(n * sizeof(float), kPageAlign));
  auto* disc = static_cast<float*>(pool.allocate_aligned(n * sizeof(float), kPageAlign));
  auto* qty = static_cast<float*>(pool.allocate_aligned(n * sizeof(float), kPageAlign));
  for (size_t i = 0; i < n; ++i) {
    price[i] = 10.0f + static_cast<float>(i % 100);
    disc[i] = 0.01f * static_cast<float>(i % 10);
    qty[i] = static_cast<float>(i % 50);
  }
  double sum_simd = 0.0, sum_metal = 0.0, ms_simd = 0.0, ms_metal = 0.0;
  uint64_t cnt_simd = 0, cnt_metal = 0;
  int used_m0 = 0, used_m1 = 0, zc0 = 0, zc1 = 0;

  ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 0,
                                  &sum_simd, &cnt_simd, &ms_simd, &used_m0, &zc0);
  ltap_metal_benchmark_filter_agg(price, disc, qty, n, 24.0f, 0.05f, 0.07f, 1,
                                  &sum_metal, &cnt_metal, &ms_metal, &used_m1, &zc1);
  CHECK(used_m0 == 0 && used_m1 == 1 && zc1 == 1);  // Verified 16 KB UMA Zero-Copy Metal!
  CHECK(cnt_simd == cnt_metal);
  CHECK(std::fabs(sum_simd - sum_metal) / std::max(1.0, sum_simd) < 1e-3);
  std::cout << "[metal] N=4M: NEON=" << ms_simd << "ms | Metal-ZeroCopy=" << ms_metal
            << "ms | zero_copy=" << zc1 << " | cnt=" << cnt_metal << "\n";

  pool.deallocate_aligned(price, n * sizeof(float), kPageAlign);
  pool.deallocate_aligned(disc, n * sizeof(float), kPageAlign);
  pool.deallocate_aligned(qty, n * sizeof(float), kPageAlign);
  CHECK(pool.used_bytes() == 0);
}

void test_route_report_count_distinct_and_null_parity(const std::string& build_dir) {
  std::string db_path = "/tmp/test_ltap_route_report.db";
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");

  sqlite3* raw = nullptr;
  CHECK(sqlite3_open(db_path.c_str(), &raw) == SQLITE_OK);
  CHECK(sqlite3_exec(raw, "PRAGMA journal_mode=WAL;", nullptr, nullptr, nullptr) == SQLITE_OK);
  CHECK(sqlite3_exec(raw,
                     "CREATE TABLE flights_test ("
                     "origin TEXT, dest TEXT, tailnum TEXT, arr_delay REAL);",
                     nullptr, nullptr, nullptr) == SQLITE_OK);
  CHECK(sqlite3_exec(raw, "BEGIN;", nullptr, nullptr, nullptr) == SQLITE_OK);
  sqlite3_stmt* ins = nullptr;
  CHECK(sqlite3_prepare_v2(raw, "INSERT INTO flights_test VALUES (?, ?, ?, ?);", -1, &ins, nullptr) == SQLITE_OK);
  const char* origins[] = {"JFK", "LGA", "EWR"};
  const char* dests[] = {"LAX", "SFO", "ORD", "MIA"};
  for (int i = 0; i < 6000; ++i) {
    sqlite3_reset(ins);
    sqlite3_bind_text(ins, 1, origins[i % 3], -1, SQLITE_STATIC);
    sqlite3_bind_text(ins, 2, dests[(i / 3) % 4], -1, SQLITE_STATIC);
    if (i % 17 == 0) {
      sqlite3_bind_null(ins, 3);  // Missing tailnum -> must be excluded from COUNT(DISTINCT tailnum)
    } else {
      std::string tail = "N" + std::to_string(100 + (i % 53));
      sqlite3_bind_text(ins, 3, tail.c_str(), -1, SQLITE_TRANSIENT);
    }
    if (i % 11 == 0) {
      sqlite3_bind_null(ins, 4);  // Missing arr_delay -> must NOT be turned into 0!
    } else {
      double delay = static_cast<double>((i % 40) - 10);  // [-10, 29]
      sqlite3_bind_double(ins, 4, delay);
    }
    CHECK(sqlite3_step(ins) == SQLITE_DONE);
  }
  sqlite3_finalize(ins);
  CHECK(sqlite3_exec(raw, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK);

  const std::string q =
      "SELECT origin, dest, count(*) AS scheduled, count(arr_delay) AS observed, "
      "count(DISTINCT tailnum) AS aircraft, "
      "sum(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS late "
      "FROM flights_test GROUP BY origin, dest ORDER BY scheduled DESC, origin, dest;";

  using Row = std::tuple<std::string, std::string, int64_t, int64_t, int64_t, int64_t>;
  std::vector<Row> expected;
  sqlite3_stmt* rst = nullptr;
  CHECK(sqlite3_prepare_v2(raw, q.c_str(), -1, &rst, nullptr) == SQLITE_OK);
  while (sqlite3_step(rst) == SQLITE_ROW) {
    expected.emplace_back(
        reinterpret_cast<const char*>(sqlite3_column_text(rst, 0)),
        reinterpret_cast<const char*>(sqlite3_column_text(rst, 1)),
        sqlite3_column_int64(rst, 2),
        sqlite3_column_int64(rst, 3),
        sqlite3_column_int64(rst, 4),
        sqlite3_column_int64(rst, 5));
  }
  sqlite3_finalize(rst);
  sqlite3_close(raw);
  CHECK(expected.size() == 12);
  // Ensure observed < scheduled (NULLs not converted to 0)
  CHECK(std::get<3>(expected[0]) < std::get<2>(expected[0]));

  auto store = std::make_shared<LtapStore>();
  RouterConfig rcfg;
  rcfg.min_rows_for_olap = 1000;
  {
    LtapConnection sync_conn(db_path, store, rcfg);
    CHECK(sync_conn.open() == SQLITE_OK);
    CHECK(sync_conn.sync_existing_tables() == SQLITE_OK);
  }

  for (const auto& ppath : test_plugins(build_dir)) {
    LtapConnection conn(db_path, store, rcfg);
    CHECK(conn.open() == SQLITE_OK);
    std::string err;
    CHECK(conn.load_plugin(ppath, "{}", err));
    auto st = conn.prepare(q);
    CHECK(st->prepare() == SQLITE_OK);
    CHECK(st->routed_to_olap());
    std::vector<Row> got;
    while (st->step() == SQLITE_ROW) {
      CHECK(st->column_type(0) == SQLITE_TEXT);
      CHECK(st->column_type(1) == SQLITE_TEXT);
      CHECK(st->column_type(2) == SQLITE_INTEGER);
      CHECK(st->column_type(3) == SQLITE_INTEGER);
      CHECK(st->column_type(4) == SQLITE_INTEGER);
      CHECK(st->column_type(5) == SQLITE_INTEGER);
      got.emplace_back(
          reinterpret_cast<const char*>(st->column_text(0)),
          reinterpret_cast<const char*>(st->column_text(1)),
          st->column_int64(2),
          st->column_int64(3),
          st->column_int64(4),
          st->column_int64(5));
    }
    CHECK(got == expected);
  }

  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");
}

void test_all_sqlite_features_and_eqp_index_guard(const std::string& build_dir) {
  std::string db_path = "/tmp/test_ltap_all_features.db";
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");

  sqlite3* raw = nullptr;
  CHECK(sqlite3_open(db_path.c_str(), &raw) == SQLITE_OK);
  CHECK(sqlite3_exec(raw, "PRAGMA journal_mode=WAL;", nullptr, nullptr, nullptr) == SQLITE_OK);
  CHECK(sqlite3_exec(raw,
                     "CREATE TABLE items ("
                     "id INTEGER PRIMARY KEY, "
                     "code TEXT UNIQUE NOT NULL, "
                     "grp TEXT NOT NULL, "
                     "val REAL, "
                     "val_stored REAL GENERATED ALWAYS AS (val * 2.0) STORED, "
                     "val_virtual REAL GENERATED ALWAYS AS (val + 10.0) VIRTUAL, "
                     "meta TEXT NOT NULL DEFAULT '{\"k\":1}');"
                     "CREATE INDEX idx_val ON items(val);"
                     "CREATE INDEX idx_partial ON items(val) WHERE val > 95.0;"
                     "CREATE INDEX idx_expr ON items(lower(code));"
                     "CREATE INDEX idx_cover ON items(grp, val);"
                     "CREATE TABLE nocase_t (id INTEGER PRIMARY KEY, name TEXT COLLATE NOCASE, n INTEGER);"
                     "CREATE TABLE wor_t (k TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID;"
                     "CREATE VIRTUAL TABLE docs_fts USING fts5(body);",
                     nullptr, nullptr, nullptr) == SQLITE_OK);
  CHECK(sqlite3_exec(raw, "BEGIN;", nullptr, nullptr, nullptr) == SQLITE_OK);
  sqlite3_stmt* ins = nullptr;
  CHECK(sqlite3_prepare_v2(raw, "INSERT INTO items(id, code, grp, val) VALUES (?, ?, ?, ?);", -1, &ins, nullptr) == SQLITE_OK);
  const char* grps[] = {"A", "B", "C", "D"};
  for (int i = 1; i <= 3000; ++i) {
    sqlite3_reset(ins);
    sqlite3_bind_int64(ins, 1, i);
    std::string code = "CODE-" + std::to_string(i);
    sqlite3_bind_text(ins, 2, code.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(ins, 3, grps[i % 4], -1, SQLITE_STATIC);
    if (i % 30 == 0) sqlite3_bind_null(ins, 4);
    else sqlite3_bind_double(ins, 4, static_cast<double>(i % 100));
    CHECK(sqlite3_step(ins) == SQLITE_DONE);
  }
  sqlite3_finalize(ins);
  CHECK(sqlite3_exec(raw,
                     "INSERT INTO nocase_t VALUES (1, 'Alpha', 10), (2, 'ALPHA', 20);"
                     "INSERT INTO wor_t VALUES ('a', 1), ('b', 2);"
                     "INSERT INTO docs_fts VALUES ('kairnsdb sqlite index acceleration');",
                     nullptr, nullptr, nullptr) == SQLITE_OK);
  CHECK(sqlite3_exec(raw, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK);
  sqlite3_close(raw);

  auto store = std::make_shared<LtapStore>();
  RouterConfig rcfg;
  rcfg.min_rows_for_olap = 1000;
  LtapConnection conn(db_path, store, rcfg);
  CHECK(conn.open() == SQLITE_OK);
  std::string err;
  CHECK(conn.load_plugin(build_dir + "/libltap_duckdb.dylib", "{}", err));
  CHECK(conn.sync_existing_tables() == SQLITE_OK);

  // 1. Selective index fast-paths MUST stay on SQLite (kSqliteIndexFastPath, 0 regressions!)
  {
    auto s_pk = conn.prepare("SELECT count(*) FROM items WHERE id = 42;");
    CHECK(!s_pk->routed_to_olap());
    CHECK(s_pk->fallback_reason() == FallbackReason::kSqliteIndexFastPath);
    CHECK(s_pk->step() == SQLITE_ROW && s_pk->column_int64(0) == 1);

    auto s_partial = conn.prepare("SELECT count(*) FROM items WHERE val > 95.0;");
    CHECK(!s_partial->routed_to_olap());
    CHECK(s_partial->fallback_reason() == FallbackReason::kSqliteIndexFastPath);
    CHECK(s_partial->step() == SQLITE_ROW && s_partial->column_int64(0) > 0);

    auto s_expr = conn.prepare("SELECT count(*) FROM items WHERE lower(code) = 'code-42';");
    CHECK(!s_expr->routed_to_olap());
    CHECK(s_expr->fallback_reason() == FallbackReason::kSqliteIndexFastPath);
    CHECK(s_expr->step() == SQLITE_ROW && s_expr->column_int64(0) == 1);

    auto s_min = conn.prepare("SELECT min(val) FROM items;");
    CHECK(!s_min->routed_to_olap());
    CHECK(s_min->fallback_reason() == FallbackReason::kSqliteIndexFastPath);
    CHECK(s_min->step() == SQLITE_ROW);
  }

  // 2. Full-table / covering-index GROUP BY & generated columns MUST accelerate on Plane 2!
  {
    auto s_gen = conn.prepare("SELECT grp, count(*), sum(val_stored), sum(val_virtual) FROM items GROUP BY grp ORDER BY grp;");
    CHECK(s_gen->routed_to_olap());
    int nrows = 0;
    while (s_gen->step() == SQLITE_ROW) {
      ++nrows;
      CHECK(s_gen->column_int64(1) == 750);
      CHECK(s_gen->column_double(2) > 0.0);
      CHECK(s_gen->column_double(3) > 0.0);
    }
    CHECK(nrows == 4);
  }

  // 3. COLLATE NOCASE, WITHOUT ROWID, JSON1, FTS5 MUST fail-closed cleanly with exact SQLite results!
  {
    auto s_nc = conn.prepare("SELECT count(*), sum(n) FROM nocase_t WHERE name = 'alpha';");
    CHECK(!s_nc->routed_to_olap());
    CHECK(s_nc->fallback_reason() == FallbackReason::kCustomCollationUnsafe);
    CHECK(s_nc->step() == SQLITE_ROW && s_nc->column_int64(0) == 2 && s_nc->column_int64(1) == 30);

    auto s_wor = conn.prepare("SELECT count(*) FROM wor_t;");
    CHECK(!s_wor->routed_to_olap());
    CHECK(s_wor->fallback_reason() == FallbackReason::kWithoutRowidTable);
    CHECK(s_wor->step() == SQLITE_ROW && s_wor->column_int64(0) == 2);

    auto s_json = conn.prepare("SELECT count(*) FROM items WHERE json_extract(meta, '$.k') = 1;");
    CHECK(!s_json->routed_to_olap());
    CHECK(s_json->fallback_reason() == FallbackReason::kUnsupportedSqlConstruct);
    CHECK(s_json->step() == SQLITE_ROW && s_json->column_int64(0) == 3000);

    auto s_fts = conn.prepare("SELECT count(*) FROM docs_fts WHERE docs_fts MATCH 'kairnsdb';");
    CHECK(!s_fts->routed_to_olap());
    CHECK(s_fts->fallback_reason() == FallbackReason::kUnsupportedSqlConstruct);
    CHECK(s_fts->step() == SQLITE_ROW && s_fts->column_int64(0) == 1);
  }

  conn.close();
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");
}

static uint64_t apply(LtapStore& store, std::vector<RowDelta> deltas) {
  CommittedBatch batch{};
  batch.deltas = std::move(deltas);
  auto lsn = store.enqueue_committed_batch(std::move(batch));
  CHECK(store.wait_for_lsn(lsn, 5000));
  return lsn;
}

void test_micro_sliced_groups(const std::string& build_dir) {
  auto store = std::make_shared<LtapStore>();
  TableSchema t;
  t.name = "items";
  t.columns = {{"label", ValueType::kText}, {"qty", ValueType::kInt64}};
  store->register_table(t);
  std::vector<int64_t> ids;
  std::vector<std::vector<RowValue>> rows;
  for (int i = 0; i < 2048; ++i) {
    ids.push_back(i);
    rows.push_back({RowValue::make_text(std::to_string(i)), RowValue::make_int(i)});
  }
  store->ingest_initial_rows("items", ids, rows);
  apply(*store, {{"items", 10, 0, DeltaOp::kDelete, {}},
                 {"items", 1024, 0, DeltaOp::kDelete, {}}});

  LtapConnection db(":memory:", store);
  CHECK(db.open() == SQLITE_OK);
  std::string err;
  CHECK(db.load_plugin(build_dir + "/libkairn_micro.dylib", "{}", err));
  auto count = db.prepare("SELECT COUNT(DISTINCT label), COUNT(DISTINCT qty) FROM items");
  CHECK(count->routed_to_olap() && count->step() == SQLITE_ROW);
  CHECK(count->column_int64(0) == 2046 && count->column_int64(1) == 2046);
  CHECK(count->step() == SQLITE_DONE);
  auto groups = db.prepare("SELECT label, SUM(qty) FROM items GROUP BY label ORDER BY label ASC");
  CHECK(groups->routed_to_olap());
  int n = 0, rc;
  while ((rc = groups->step()) == SQLITE_ROW) {
    auto id = std::stoi(reinterpret_cast<const char*>(groups->column_text(0)));
    CHECK(id != 10 && id != 1024 && groups->column_int64(1) == id);
    ++n;
  }
  CHECK(rc == SQLITE_DONE && n == 2046);

  // Unsupported expressions must fail at compile time, before opening a scan.
  auto* plugin = db.plugin();
  for (auto sql : {"DELETE FROM items", "SELECT DISTINCT label FROM items", "SELECT COUNT(*)",
                   "SELECT COUNT(*) FROM items GROUP BY label, qty, rowid",
                   "SELECT COUNT(*) FROM items ORDER BY lower(label)",
                   "SELECT COUNT(*) FROM items WHERE qty LIKE '1%'",
                   "SELECT COUNT(*) FROM items WHERE qty > label",
                   "SELECT COUNT(DISTINCT qty + 1) FROM items",
                   "SELECT COUNT(qty + 1) FROM items", "SELECT label FROM items",
                   "SELECT label FROM items GROUP BY label"}) {
    void* plan = nullptr;
    char* msg = nullptr;
    CHECK(plugin->vtable.compile_sql(plugin->engine, sql, &plan, &msg) != 0);
    CHECK(!plan && msg);
    plugin->vtable.free_error(plugin->engine, msg);
  }
}

void test_visible_rows(const std::string& build_dir) {
  auto store = std::make_shared<LtapStore>();
  TableSchema ts;
  ts.name = "orders";
  ts.columns = {{"country", ValueType::kText}, {"amount", ValueType::kInt64}};
  store->register_table(ts);
  auto india = [](int x) {
    return std::vector<RowValue>{RowValue::make_text("India"), RowValue::make_int(x)};
  };
  std::vector<int64_t> ids{101, 102, 103};
  std::vector<std::vector<RowValue>> rows{
      india(100), {RowValue::make_text("Spain"), RowValue::make_int(200)}, india(300)};
  for (int i = 0; i < 1000; ++i) {
    ids.push_back(104 + i);
    rows.push_back({RowValue::make_text("Spain"), RowValue::make_int(0)});
  }
  store->ingest_initial_rows("orders", ids, rows);
  auto verify = [&](int expected, int count) {
    CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == size_t(count));
    for (const auto& plugin : test_plugins(build_dir)) {
      LtapConnection conn(":memory:", store);
      CHECK(conn.open() == SQLITE_OK);
      std::string err;
      CHECK(conn.load_plugin(plugin, "{}", err));
      auto q = conn.prepare("SELECT country, SUM(amount), COUNT(*) FROM orders GROUP BY country");
      CHECK(q->routed_to_olap());
      int groups = 0, n = 0, rc;
      while ((rc = q->step()) == SQLITE_ROW) {
        std::string key(reinterpret_cast<const char*>(q->column_text(0)));
        CHECK(key == "India" || key == "Spain");
        CHECK(q->column_int64(1) == (key == "India" ? expected : 200));
        n += q->column_int64(2);
        ++groups;
      }
      CHECK(rc == SQLITE_DONE && groups == 2 && n == count);
    }
  };
  verify(400, 1003);
  apply(*store, {{"orders", 101, 101, DeltaOp::kUpdate, india(500)}});
  verify(800, 1003);
  store->compact_now("orders");
  verify(800, 1003);
  apply(*store, {{"orders", 101, 101, DeltaOp::kUpdate, india(600)}});
  apply(*store, {{"orders", 101, 101, DeltaOp::kUpdate, india(700)}});
  verify(1000, 1003);
  apply(*store, {{"orders", 101, 0, DeltaOp::kDelete, {}}});
  verify(300, 1002);
  apply(*store, {{"orders", 0, 101, DeltaOp::kInsert, india(100)}});
  verify(400, 1003);

  // A gap in a nullable column must preserve the bitmap's original bit offsets.
  ts.name = "nullable";
  ts.columns = {{"n", ValueType::kInt64}};
  store->register_table(ts);
  store->ingest_initial_rows("nullable", {1,2,3,4,5},
      {{RowValue::make_null()}, {RowValue::make_int(2)}, {RowValue::make_int(3)},
       {RowValue::make_null()}, {RowValue::make_int(5)}}, store->applied_lsn());
  auto lsn = apply(*store, {{"nullable",2,0,DeltaOp::kDelete,{}},
                            {"nullable",3,0,DeltaOp::kDelete,{}}});
  ArrowArrayStream stream{};
  CHECK(store->export_table_arrow_stream("nullable", lsn, &stream) == 0);
  ArrowArray b{};
  for (int offset : {0,3}) {
    CHECK(stream.get_next(&stream, &b) == 0 && b.release);
    CHECK(b.offset == 0 && b.length == (offset ? 2 : 1));
    CHECK(b.children[0]->offset == offset && b.children[0]->length == b.length);
    CHECK(b.children[0]->null_count == 1);
    b.release(&b);
  }
  CHECK(stream.get_next(&stream, &b) == 0 && !b.release);
  stream.release(&stream);
}

void test_pinned_readers() {
  LtapStore store;
  TableSchema t;
  t.name = "t";
  t.columns = {{"x", ValueType::kInt64}};
  store.register_table(t);
  store.ingest_initial_rows("t", {1,2}, {{RowValue::make_int(100)}, {RowValue::make_int(300)}});
  auto old = store.current_manifest();
  apply(store, {{"t",1,1,DeltaOp::kUpdate,{RowValue::make_int(500)}}});
  auto newer = store.current_manifest();
  store.compact_now("t");

  // Open after publication and compaction. Both views remain independently readable.
  auto sum = [](std::shared_ptr<const Manifest> m) {
    ArrowArrayStream input{};
    if (LtapStore::c_open_snapshot_stream(const_cast<Manifest*>(m.get()), "t",
                                          m->snapshot_lsn, &input)) return int64_t(-1);
    int64_t result = 0;
    ArrowArray b{};
    while (true) {
      if (input.get_next(&input, &b)) { result = -1; break; }
      if (!b.release) break;
      auto* col = b.children[0];
      auto* values = static_cast<const int64_t*>(col->buffers[1]);
      for (int64_t i = 0; i < b.length; ++i) result += values[col->offset + i];
      b.release(&b);
    }
    input.release(&input);
    return result;
  };
  int64_t a, b, c;
  std::thread first([&] { a = sum(old); });
  std::thread second([&] { b = sum(newer); });
  std::thread third([&] { c = sum(newer); });
  apply(store, {{"t",1,0,DeltaOp::kDelete,{}}});
  first.join(); second.join(); third.join();
  CHECK(a == 400 && b == 800 && c == 800);
  ArrowArrayStream in{};
  CHECK(store.export_table_arrow_stream("t", old->snapshot_lsn, &in) != 0);
  CHECK(store.export_table_arrow_stream("t", store.applied_lsn(), &in) == 0);
  ArrowArray batch{};
  CHECK(in.get_next(&in, &batch) == 0 && batch.release);
  int rc = 0;
  std::thread intruder([&] {
    ArrowArray extra{};
    rc = in.get_next(&in, &extra);
  });
  intruder.join();
  CHECK(rc == EPERM);
  in.release(&in);
  CHECK(batch.length == 1);
  batch.release(&batch);

  // Pin four independent views before each write, then scan them as the
  // applier and compactor publish the next version. No test counter is shared.
  std::barrier start(5);
  std::atomic<bool> valid{true};
  std::vector<std::thread> readers;
  constexpr int rounds = 40;
  for (int r = 0; r < 4; ++r) {
    readers.emplace_back([&] {
      for (int i = 0; i < rounds; ++i) {
        auto pinned = store.current_manifest();
        start.arrive_and_wait();
        if (sum(pinned) != 300 + i) valid.store(false);
        start.arrive_and_wait();
      }
    });
  }
  for (int i = 0; i < rounds; ++i) {
    start.arrive_and_wait();
    apply(store, {{"t",2,2,DeltaOp::kUpdate,{RowValue::make_int(301 + i)}}});
    if (i % 4 == 0) store.compact_now();
    start.arrive_and_wait();
  }
  for (auto& thread : readers) thread.join();
  CHECK(valid.load() && sum(store.current_manifest()) == 300 + rounds);
}

void test_temp_shadowing(const std::string& build_dir) {
  auto store = std::make_shared<LtapStore>();
  RouterConfig cfg;
  cfg.min_rows_for_olap = 1;
  LtapConnection db(":memory:", store, cfg);
  CHECK(db.open() == SQLITE_OK);
  std::string err;
  CHECK(db.load_plugin(build_dir + "/libkairn_micro.dylib", "{}", err));
  CHECK(db.exec("CREATE TABLE orders(amount INTEGER); INSERT INTO orders VALUES (800);"
                "CREATE TABLE other(x INTEGER); INSERT INTO other VALUES (42)") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  const char* sql = "SELECT SUM(amount) FROM orders";
  auto prepared = db.prepare(sql);
  CHECK(prepared->routed_to_olap());
  CHECK(db.exec("CREATE TEMP TABLE OrDeRs(amount INTEGER); INSERT INTO temp.orders VALUES (7)") == SQLITE_OK);
  auto check_local = [](LtapStmt& stmt, int expected) {
    CHECK(stmt.step() == SQLITE_ROW);
    CHECK(stmt.column_type(0) == SQLITE_INTEGER && stmt.column_int64(0) == expected);
    CHECK(!stmt.routed_to_olap());
    CHECK(stmt.step() == SQLITE_DONE);
  };
  check_local(*db.prepare(sql), 7);
  // Reloading main must not change which table an unqualified name denotes.
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  check_local(*db.prepare(sql), 7);
  check_local(*prepared, 7);
  CHECK(prepared->fallback_reason() == FallbackReason::kTempSchema);
  auto unrelated = db.prepare("SELECT SUM(x) FROM other");
  CHECK(unrelated->routed_to_olap() && unrelated->step() == SQLITE_ROW);
  CHECK(unrelated->column_int64(0) == 42);
  CHECK(unrelated->step() == SQLITE_DONE);
  CHECK(db.exec("DROP TABLE temp.orders; CREATE TEMP VIEW orders AS SELECT 9 AS amount") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  check_local(*db.prepare(sql), 9);
  CHECK(db.exec("DROP VIEW temp.orders") == SQLITE_OK);
  if (!has_preupdate_api()) {
    // Without capture, every write invalidates the analytical copy.
    CHECK(store->current_manifest()->tables.empty());
    check_local(*db.prepare(sql), 800);
    CHECK(db.sync_existing_tables() == SQLITE_OK);
  }
  auto restored = db.prepare(sql);
  CHECK(restored->routed_to_olap() && restored->step() == SQLITE_ROW);
  CHECK(restored->column_int64(0) == 800);
}

void test_row_identity() {
  auto store = std::make_shared<LtapStore>();
  LtapConnection db(":memory:", store);
  CHECK(db.open() == SQLITE_OK);
  CHECK(db.exec(R"SQL(
    CREATE TABLE shadow(RowID INTEGER, "_rowid_" INTEGER, x TEXT);
    INSERT INTO shadow VALUES (42,42,'a'),(42,42,'b');
    CREATE TABLE unsafe(rowid INTEGER, oid INTEGER, _rowid_ INTEGER);
    INSERT INTO unsafe VALUES(7,7,7);
    CREATE TABLE keyed(id INTEGER PRIMARY KEY, x TEXT);
    INSERT INTO keyed VALUES(101,'a'),(103,'b');
    CREATE TABLE wr(rowid TEXT PRIMARY KEY) WITHOUT  ROWID;
    INSERT INTO wr VALUES('x');
  )SQL") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  auto m = store->current_manifest();
  CHECK(m->tables.at("shadow")->segments.at(0)->rowids == std::vector<int64_t>({1,2}));
  CHECK(m->tables.at("keyed")->segments.at(0)->rowids == std::vector<int64_t>({101,103}));
  for (auto name : {"unsafe", "wr"}) {
    CHECK(m->tables.at(name)->segments.empty());
    auto r = db.router().route(std::string("SELECT COUNT(*) FROM ") + name, *m,
                               false, false, LTAP_CAP_SUBSTRAIT_V1);
    CHECK(r.reason == FallbackReason::kWithoutRowidTable);
  }
}

// These checks run real writes through the C++ shim at the default routing
// threshold. SQLite reads the same database and supplies the expected values.
static void check_numeric_stmt(LtapConnection& db, const char* sql, LtapStmt& actual,
                               bool expect_olap) {
  sqlite3_stmt* expected = nullptr;
  CHECK(sqlite3_prepare_v2(db.raw_db(), sql, -1, &expected, nullptr) == SQLITE_OK);
  CHECK(sqlite3_step(expected) == SQLITE_ROW);
  CHECK(actual.step() == SQLITE_ROW);
  CHECK(actual.routed_to_olap() == expect_olap);
  CHECK(actual.column_count() == sqlite3_column_count(expected));
  for (int c = 0; c < actual.column_count(); ++c) {
    int type = sqlite3_column_type(expected, c);
    CHECK(actual.column_type(c) == type);
    if (type == SQLITE_INTEGER) {
      CHECK(actual.column_int64(c) == sqlite3_column_int64(expected, c));
    } else {
      CHECK(type == SQLITE_FLOAT);
      // The fixture uses exactly representable whole amounts.
      CHECK(actual.column_double(c) == sqlite3_column_double(expected, c));
    }
  }
  CHECK(actual.step() == SQLITE_DONE);
  CHECK(sqlite3_step(expected) == SQLITE_DONE);
  CHECK(sqlite3_finalize(expected) == SQLITE_OK);
}

static void check_numeric_query(LtapConnection& db, const char* sql, bool expect_olap) {
  check_numeric_stmt(db, sql, *db.prepare(sql), expect_olap);
}

void test_default_sqlite_parity(const std::string& build_dir) {
  const bool capture = has_preupdate_api();
  for (const auto& plugin : test_plugins(build_dir)) {
    std::cout << "[SQLite parity] " << plugin << std::endl;
    auto store = std::make_shared<LtapStore>();
    auto path = temporary_db_path();
    LtapConnection db(path, store);
    CHECK(db.open() == SQLITE_OK);
    std::string err;
    CHECK(db.load_plugin(plugin, "{}", err));
    CHECK(db.exec(R"SQL(
      CREATE TABLE orders(id INTEGER PRIMARY KEY, amount REAL);
      INSERT INTO orders VALUES(1,100),(2,300);
      WITH RECURSIVE r(n) AS (VALUES(3) UNION ALL SELECT n+1 FROM r WHERE n<1002)
        INSERT INTO orders SELECT n,0 FROM r;
      CREATE TABLE measurements(x NUMERIC);
    )SQL") == SQLITE_OK);
    CHECK(db.sync_existing_tables() == SQLITE_OK);
    const char* totals = "SELECT SUM(amount), COUNT(*) FROM orders";
    auto prepared = db.prepare(totals);
    check_numeric_stmt(db, totals, *prepared, true);
    CHECK(prepared->reset() == SQLITE_OK);

    CHECK(db.exec(R"SQL(
      BEGIN;
      INSERT OR REPLACE INTO orders VALUES(1,500);
      SAVEPOINT keep;
      DELETE FROM orders;
      ROLLBACK TO keep;
      RELEASE keep;
      COMMIT;
    )SQL") == SQLITE_OK);
    auto committed = db.last_committed_lsn();
    CHECK(store->wait_for_lsn(committed));
    CHECK((committed != 0) == capture);
    if (!capture) CHECK(store->current_manifest()->tables.empty());
    check_numeric_stmt(db, totals, *prepared, capture);
    prepared.reset();
    CHECK(db.exec("BEGIN; UPDATE orders SET amount=10; ROLLBACK") == SQLITE_OK);
    CHECK(db.last_committed_lsn() == committed);
    check_numeric_query(db, totals, capture);

    CHECK(db.exec(R"SQL(
      WITH RECURSIVE r(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM r WHERE n<1002)
        INSERT INTO measurements SELECT 9007199254740992+(n%2) FROM r;
    )SQL") == SQLITE_OK);
    CHECK(store->wait_for_lsn(db.last_committed_lsn()));
    auto verify = [&](bool accelerated) {
      check_numeric_query(db, totals, accelerated);
      check_numeric_query(db, "SELECT COUNT(x) FROM measurements", accelerated);
      // Micro's large-integer COUNT(DISTINCT) is tracked in issue #8.
      if (plugin != build_dir + "/libkairn_micro.dylib") {
        check_numeric_query(db, "SELECT COUNT(DISTINCT x) FROM measurements", accelerated);
      }
    };
    verify(capture);
    store->compact_now();
    verify(capture);
    if (!capture && plugin == datafusion_plugin()) {
      // Resync without WAL capture can reuse the old address and LSN.
      // DataFusion can then reuse a stale table from its previous context.
      std::cout << "[SQLite parity] No pre-update hook, testing resync with fresh DataFusion context\n";
      CHECK(db.load_plugin(plugin, "{}", err));
    }
    CHECK(db.sync_existing_tables() == SQLITE_OK);
    verify(true);

    CHECK(db.exec("CREATE TEMP TABLE orders(amount INTEGER); INSERT INTO temp.orders VALUES(7)") == SQLITE_OK);
    check_numeric_query(db, totals, false);
    CHECK(db.sync_existing_tables() == SQLITE_OK);
    check_numeric_query(db, totals, false);
    // Temporary objects belong to one connection, even with a shared store.
    {
      LtapConnection peer(path, store);
      CHECK(peer.open() == SQLITE_OK);
      CHECK(peer.load_plugin(plugin, "{}", err));
      check_numeric_query(peer, totals, true);
    }
    db.close();
    std::filesystem::remove(path);
  }
}

void test_sql_capture(const std::string& build_dir) {
  auto store = std::make_shared<LtapStore>();
  RouterConfig cfg;
  cfg.min_rows_for_olap = 1;
  cfg.strict_ryow = true;
  auto path = temporary_db_path();
  LtapConnection db(path, store, cfg);
  CHECK(db.open() == SQLITE_OK);
  CHECK(db.exec("CREATE TABLE orders(rowid INTEGER, amount INTEGER UNIQUE);"
                "INSERT INTO orders VALUES (42,100),(42,300)") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  std::string err;
  CHECK(db.load_plugin(build_dir + "/libkairn_micro.dylib", "{}", err));
  auto verify = [&](int total, int n) {
    auto q = db.prepare("SELECT SUM(amount), COUNT(*) FROM orders");
    CHECK(q->step() == SQLITE_ROW && q->column_int64(0) == total && q->column_int64(1) == n);
    CHECK(q->step() == SQLITE_DONE);
    if (has_preupdate_api()) CHECK(q->routed_to_olap());
  };
  verify(400, 2);
  CHECK(db.exec("UPDATE orders SET amount=500 WHERE _rowid_=1") == SQLITE_OK);
  verify(800, 2);
  if (!has_preupdate_api()) {
    CHECK(store->current_manifest()->tables.empty());
    db.close();
    std::filesystem::remove(path);
    return;
  }
  CHECK(db.last_committed_lsn() > 0);
  CHECK(db.exec(R"SQL(BEGIN; SAVEPOINT x; UPDATE orders SET amount=200 WHERE _rowid_=1;
                  SAVEPOINT " x"; UPDATE orders SET amount=400 WHERE _rowid_=1;
                  ROLLBACK TO X; COMMIT)SQL") == SQLITE_OK);
  verify(800, 2);
  auto lsn = db.last_committed_lsn();
  CHECK(db.exec("BEGIN; UPDATE orders SET amount=600 WHERE _rowid_=1;"
                "SAVEPOINT \"one two\"; DELETE FROM orders; ROLLBACK TO \"one two\";"
                "RELEASE \"one two\"; UPDATE orders SET amount=700 WHERE _rowid_=1;") == SQLITE_OK);
  CHECK(db.last_committed_lsn() == lsn);
  CHECK(db.exec("INSERT INTO orders VALUES (42,50),(42,300)") == SQLITE_CONSTRAINT);
  CHECK(db.exec("COMMIT") == SQLITE_OK);
  verify(1000, 2);
  CHECK(db.exec("BEGIN; DELETE FROM orders; ROLLBACK") == SQLITE_OK);
  verify(1000, 2);
  auto stmt = db.prepare("UPDATE orders SET amount=?, _rowid_=7 WHERE _rowid_=1");
  CHECK(stmt->bind_int64(1, 200) == SQLITE_OK);
  CHECK(stmt->step() == SQLITE_DONE);
  stmt.reset();
  verify(500, 2);
  CHECK(db.exec("BEGIN; DELETE FROM orders WHERE _rowid_=7;"
                "INSERT INTO orders(_rowid_,amount) VALUES(7,400);"
                "INSERT INTO orders(_rowid_,amount) VALUES(9,900);"
                "DELETE FROM orders WHERE _rowid_=9; COMMIT") == SQLITE_OK);
  verify(700, 2);
  CHECK(db.exec("DELETE FROM orders WHERE _rowid_=7") == SQLITE_OK);
  verify(300, 1);
  store->compact_now("orders");
  verify(300, 1);
  CHECK(db.exec("INSERT INTO orders VALUES(42,1.5)") == SQLITE_OK);
  {
    auto q = db.prepare("SELECT sum(amount) FROM orders");
    CHECK(q->step() == SQLITE_ROW && q->column_double(0) == 301.5);
    CHECK(!q->routed_to_olap());
  }
  CHECK(db.exec("CREATE TABLE real_values(x REAL) STRICT; INSERT INTO real_values VALUES (2)") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  CHECK(db.exec("INSERT INTO real_values VALUES(4)") == SQLITE_OK);
  {
    auto q = db.prepare("SELECT SUM(x) FROM real_values");
    CHECK(q->step() == SQLITE_ROW && q->column_double(0) == 6.0);
    CHECK(q->routed_to_olap());
  }

  // INTEGER values in NUMERIC and DECIMAL columns must remain exact through
  // WAL replay. These two adjacent integers have the same double representation.
  CHECK(db.exec("CREATE TABLE measurements(x NUMERIC, y DECIMAL(24,0), z REAL)") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  CHECK(db.exec("INSERT INTO measurements VALUES (9007199254740992, -9007199254740992, 1),"
                " (9007199254740993, -9007199254740993, 2)") == SQLITE_OK);
  CHECK(store->wait_for_lsn(db.last_committed_lsn()));
  auto verify_numeric = [&] {
    const char* sql = "SELECT COUNT(DISTINCT x), COUNT(DISTINCT y), MAX(x), MIN(y) FROM measurements";
    check_numeric_query(db, sql, true);
    const auto snapshot = store->current_manifest()->tables.at("measurements");
    for (const auto& seg : snapshot->segments) {
      CHECK(seg->columns[0]->physical_type == ValueType::kInt64);
      CHECK(seg->columns[1]->physical_type == ValueType::kInt64);
      CHECK(seg->columns[2]->physical_type == ValueType::kDouble);
    }
  };
  CHECK(db.load_plugin(build_dir + "/libltap_duckdb.dylib", "{}", err));
  verify_numeric();
  CHECK(db.exec("UPDATE measurements SET x=9007199254740995 WHERE rowid=2") == SQLITE_OK);
  CHECK(store->wait_for_lsn(db.last_committed_lsn()));
  verify_numeric();
  store->compact_now("measurements");
  verify_numeric();
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  verify_numeric();

  // A mixed segment may use a double buffer even though its original integer
  // range makes promotion unsafe. Compaction must retain the fallback.
  CHECK(db.exec("CREATE TABLE mixed_values(x NUMERIC)") == SQLITE_OK);
  CHECK(db.sync_existing_tables() == SQLITE_OK);
  CHECK(db.exec("INSERT INTO mixed_values VALUES(9007199254740992),(9007199254740993),(1.5);"
                "INSERT INTO mixed_values VALUES(4.5)") == SQLITE_OK);
  CHECK(store->wait_for_lsn(db.last_committed_lsn()));
  auto verify_mixed = [&] {
    auto q = db.prepare("SELECT COUNT(DISTINCT x) FROM mixed_values");
    CHECK(q->step() == SQLITE_ROW && q->column_type(0) == SQLITE_INTEGER);
    CHECK(q->column_int64(0) == 4);
    CHECK(!q->routed_to_olap() && q->fallback_reason() == FallbackReason::kMixedColumnTypeUnsafe);
    CHECK(q->step() == SQLITE_DONE);
  };
  verify_mixed();
  store->compact_now("mixed_values");
  verify_mixed();
  db.close();
  std::filesystem::remove(path);
}

void test_segment_deletes() {
  LtapStore store;
  TableSchema t;
  t.name = "t";
  t.columns = {{"x", ValueType::kInt64}};
  store.register_table(t);
  store.ingest_initial_rows("t", {90, -1, 8, 42},
      {{RowValue::make_int(1)}, {RowValue::make_int(2)},
       {RowValue::make_int(3)}, {RowValue::make_int(4)}});
  auto snapshot = [&] { return store.current_manifest()->tables.at("t"); };
  auto base = snapshot();
  apply(store, {{"t",42,0,DeltaOp::kDelete,{}},
                {"t",-1,-1,DeltaOp::kUpdate,{RowValue::make_int(5)}}});
  auto first = snapshot();
  const auto& hidden = first->deleted_rowids->positions(0);
  CHECK(base->deleted_rowids->empty() && hidden.size() == 2 && hidden[0] == 1 && hidden[1] == 3);
  apply(store, {{"t",0,42,DeltaOp::kInsert,{RowValue::make_int(6)}}});
  CHECK(snapshot()->deleted_rowids == first->deleted_rowids);
  apply(store, {{"t",-1,0,DeltaOp::kDelete,{}}});
  auto second = snapshot();
  CHECK(&second->deleted_rowids->positions(0) == &hidden);
  CHECK(first->deleted_rowids->positions(1).empty());
  CHECK(second->deleted_rowids->positions(1).at(0) == 0);
  apply(store, {{"t",8,0,DeltaOp::kDelete,{}}, {"t",90,0,DeltaOp::kDelete,{}}});
  CHECK(snapshot()->deleted_rowids->count() == 5 && snapshot()->total_live_rows == 1);
  ArrowArrayStream in{};
  CHECK(store.export_table_arrow_stream("t", store.applied_lsn(), &in) == 0);
  ArrowArray b{};
  CHECK(in.get_next(&in, &b) == 0 && b.release && b.length == 1);
  CHECK(b.children[0]->offset == 0 && static_cast<const int64_t*>(b.children[0]->buffers[1])[0] == 6);
  b.release(&b);
  CHECK(in.get_next(&in, &b) == 0 && !b.release);
  in.release(&in);
  store.compact_now();
  CHECK(snapshot()->deleted_rowids->empty() && snapshot()->segments.size() == 1);
  apply(store, {{"t",42,0,DeltaOp::kDelete,{}}});
  CHECK(snapshot()->deleted_rowids->positions(0).at(0) == 0);
  CHECK(snapshot()->total_live_rows == 0);
  store.compact_now();
  CHECK(snapshot()->segments.empty());
  CHECK(hidden[0] == 1 && hidden[1] == 3);
  apply(store, {{"t",123,0,DeltaOp::kDelete,{}}});
  CHECK(!store.current_manifest()->tables.count("t"));
  store.register_table(t);
  store.ingest_initial_rows("t", {9,9}, {{RowValue::make_int(3)}, {RowValue::make_int(4)}});
  CHECK(!store.current_manifest()->tables.count("t"));
}

void test_snapshot_reclamation(const std::string& build_dir) {
  TableSchema t;
  t.name = "t";
  t.columns = {{"x", ValueType::kInt64}};
  auto row = [](int x) { return std::vector<RowValue>{RowValue::make_int(x)}; };
  auto store = std::make_shared<LtapStore>();
  store->register_table(t);
  store->ingest_initial_rows("t", {1,2}, {row(10),row(20)});
  RouterConfig cfg;
  cfg.min_rows_for_olap = 1;
  LtapConnection reader(":memory:", store, cfg);
  CHECK(reader.open() == SQLITE_OK);
  std::string err;
  CHECK(reader.load_plugin(build_dir + "/libkairn_micro.dylib", "{}", err));
  auto q = reader.prepare("SELECT SUM(x) FROM t");
  CHECK(q->routed_to_olap() && q->step() == SQLITE_ROW && q->column_int64(0) == 30);
  std::weak_ptr<const Manifest> original = store->current_manifest();
  apply(*store, {{"t",1,1,DeltaOp::kUpdate,row(11)}});
  std::weak_ptr<const Manifest> interim = store->current_manifest();
  store->compact_now();
  CHECK(!original.expired() && interim.expired());
  CHECK(q->step() == SQLITE_DONE && original.expired());
  CHECK(q->step() == SQLITE_DONE);
  CHECK(q->reset() == SQLITE_OK && q->step() == SQLITE_ROW && q->column_int64(0) == 31);
  CHECK(q->reset() == SQLITE_OK);

  std::weak_ptr<const Manifest> guarded = store->current_manifest();
  {
    EpochManager::ReadGuard guard(store->epoch_manager());
    store->invalidate_all_tables();
    CHECK(!guarded.expired());
  }
  CHECK(guarded.expired() && store->memory_pool().used_bytes() == 0);

  // Keep the stream beyond store shutdown, then the batch beyond stream release.
  ArrowArrayStream in{};
  std::weak_ptr<MemoryPool> budget;
  {
    LtapStore source;
    source.register_table(t);
    source.ingest_initial_rows("t", {1,2}, {row(10),row(20)});
    apply(source, {{"t",1,0,DeltaOp::kDelete,{}}});
    auto snap = source.current_manifest()->tables.at("t");
    budget = snap->segments[0]->columns[0]->pool;
    CHECK(snap->deleted_rowids->positions(0).get_allocator().pool == budget.lock());
    CHECK(source.export_table_arrow_stream("t", source.applied_lsn(), &in) == 0);
  }
  CHECK(!budget.expired());
  ArrowArray b{};
  CHECK(in.get_next(&in, &b) == 0 && b.release && b.length == 1);
  in.release(&in);
  CHECK(static_cast<const int64_t*>(b.children[0]->buffers[1])[b.children[0]->offset] == 20);
  b.release(&b);
  CHECK(budget.expired());

  LtapStore tiny(kPageAlign + 1024);
  tiny.register_table(t);
  tiny.ingest_initial_rows("t", {1}, {row(10)});
  CHECK(tiny.current_manifest()->tables.empty() && tiny.memory_pool().oom_rejections());
  CHECK(tiny.memory_pool().used_bytes() == 0);
  LtapStore limited(2 * kPageAlign + 1024);
  limited.register_table(t);
  limited.ingest_initial_rows("t", {1}, {row(10)});
  auto before = limited.current_manifest();
  CHECK(before->tables.size() == 1);
  auto failed = apply(limited, {{"t",1,1,DeltaOp::kUpdate,row(30)}});
  CHECK(limited.current_manifest()->tables.empty());
  CHECK(limited.memory_pool().oom_rejections() && before->tables.at("t")->total_live_rows == 1);
  before.reset();
  limited.invalidate_all_tables();
  CHECK(limited.memory_pool().used_bytes() == 0);
  limited.register_table(t);
  CHECK(apply(limited, {{"t",0,2,DeltaOp::kInsert,row(40)}}) > failed);
  CHECK(limited.current_manifest()->tables.at("t")->total_live_rows == 1);

  LtapStore tight(4 * kPageAlign + 1024);
  tight.register_table(t);
  tight.ingest_initial_rows("t", {1}, {row(10)});
  apply(tight, {{"t",0,2,DeltaOp::kInsert,row(20)}});
  tight.compact_now();
  CHECK(tight.memory_pool().oom_rejections() > 0);
  CHECK(tight.current_manifest()->tables.at("t")->segments.size() == 2);
  apply(tight, {{"t",2,0,DeltaOp::kDelete,{}}});
  CHECK(tight.current_manifest()->tables.at("t")->total_live_rows == 1);
}

int main(int argc, char** argv) {
  std::string build_dir = (argc > 1) ? argv[1] : ".";
  test_default_sqlite_parity(build_dir);
  test_micro_sliced_groups(build_dir);
  test_visible_rows(build_dir);
  test_pinned_readers();
  test_temp_shadowing(build_dir);
  test_row_identity();
  test_sql_capture(build_dir);
  test_segment_deletes();
  test_snapshot_reclamation(build_dir);
  if (argc == 3 && std::string(argv[2]) == "--regressions") {
    std::cout << "REGRESSION TESTS PASSED (" << g_pass << " assertions)" << std::endl;
    return 0;
  }
  test_memory_pool_and_bump_arena();
  test_epoch_based_reclamation();
  test_bitpacking_roundtrip();
  test_three_tier_type_guard_and_router();
  test_savepoint_and_rollback_stack();
  test_end_to_end_plugin_swap(build_dir + "/libltap_duckdb.dylib", "duckdb");

  std::string df_plugin = datafusion_plugin();
  if (std::filesystem::exists(df_plugin)) {
    test_end_to_end_plugin_swap(df_plugin, "datafusion");
  }
  test_route_report_count_distinct_and_null_parity(build_dir);
  test_all_sqlite_features_and_eqp_index_guard(build_dir);
  test_metal_uma_zero_copy_vs_neon_simd();
  std::cout << "ALL TESTS PASSED (" << g_pass << " assertions)\n";
  return 0;
}
