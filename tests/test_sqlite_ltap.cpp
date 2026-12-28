#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
  // Reader released; ~ReadGuard() automatically drains retired items on guard exit!
  CHECK(freed.load() == 1);
  CHECK(ebr.reclaimed_total() == 1);
  CHECK(ebr.try_reclaim() == 0);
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

  std::vector<std::string> plugins = {
      build_dir + "/libkairn_micro.dylib",
      build_dir + "/libltap_duckdb.dylib",
  };
  std::string df_plugin = "/Users/keshavsingh/Documents/CodingStuff/kairnsdb/plugins/datafusion/target/release/libltap_datafusion.dylib";
  if (std::filesystem::exists(df_plugin)) plugins.push_back(df_plugin);

  for (const auto& ppath : plugins) {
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

void test_mvcc_delete_vector_and_stream(const std::string& build_dir) {
  auto store = std::make_shared<LtapStore>();
  TableSchema ts;
  ts.name = "orders";
  ts.columns = {{"id", ValueType::kInt64}, {"amt", ValueType::kDouble}, {"tag", ValueType::kText}};
  store->register_table(ts);

  // Helper to scan ArrowArrayStream and collect total rows, sum(id), sum(amt), null count of tag, and batch data ptrs
  struct StreamSummary {
    int64_t rows = 0;
    int64_t sum_id = 0;
    double sum_amt = 0.0;
    int64_t tag_nulls = 0;
    int64_t batches = 0;
    std::vector<const void*> col0_ptrs;
    std::vector<std::string> tags;
  };
  auto scan_orders = [&](uint64_t lsn, bool collect_tags = false) -> StreamSummary {
    StreamSummary out;
    ArrowArrayStream stream{};
    CHECK(store->export_table_arrow_stream("orders", lsn, &stream) == 0);
    ArrowSchema schema{};
    CHECK(stream.get_schema(&stream, &schema) == 0);
    CHECK(schema.n_children == 3);
    while (true) {
      ArrowArray batch{};
      CHECK(stream.get_next(&stream, &batch) == 0);
      if (!batch.release) break;
      CHECK(batch.length > 0);  // Never emit 0-row batches!
      ++out.batches;
      out.rows += batch.length;
      out.col0_ptrs.push_back(batch.children[0]->buffers[1]);
      const auto* ids = static_cast<const int64_t*>(batch.children[0]->buffers[1]);
      const auto* amts = static_cast<const double*>(batch.children[1]->buffers[1]);
      const auto* tag_bm = static_cast<const uint8_t*>(batch.children[2]->buffers[0]);
      const auto* tag_offs = static_cast<const int32_t*>(batch.children[2]->buffers[1]);
      const auto* tag_data = static_cast<const char*>(batch.children[2]->buffers[2]);
      out.tag_nulls += batch.children[2]->null_count;
      for (int64_t r = 0; r < batch.length; ++r) {
        out.sum_id += ids[r];
        out.sum_amt += amts[r];
        if (collect_tags && tag_bm && ((tag_bm[r >> 3] >> (r & 7)) & 1u)) {
          out.tags.emplace_back(tag_data + tag_offs[r],
                                static_cast<size_t>(tag_offs[r + 1] - tag_offs[r]));
        }
      }
      batch.release(&batch);
    }
    schema.release(&schema);
    stream.release(&stream);
    return out;
  };

  // 1. Ingest 1,000 initial rows at LSN 1
  std::vector<int64_t> rids(1000);
  std::vector<std::vector<RowValue>> rows(1000);
  for (int i = 0; i < 1000; ++i) {
    rids[i] = i + 1;
    rows[i] = {RowValue::make_int(i + 1), RowValue::make_double(10.0),
               (i % 10 == 0) ? RowValue::make_null() : RowValue::make_text("t" + std::to_string(i + 1))};
  }
  store->ingest_initial_rows("orders", rids, rows, 1);

  // Pin snapshot at LSN 1 before any mutations
  SnapshotPin pin_lsn1 = store->pin_current_snapshot();
  CHECK(pin_lsn1.snapshot_lsn() == 1);

  // Clean segment zero-copy check: exported buffer pointer MUST equal base segment's data pointer
  const void* base_col0_ptr = store->current_manifest()->tables.at("orders")->segments[0]->base->columns[0]->data;
  auto s1 = scan_orders(1);
  CHECK(s1.rows == 1000);
  CHECK(std::fabs(s1.sum_amt - 10000.0) < 1e-6);
  CHECK(s1.tag_nulls == 100);
  CHECK(s1.batches == 1 && s1.col0_ptrs[0] == base_col0_ptr);

  // 2. Commit DELETE rowid=1 + UPDATE rowid=2 (amt=50.0) WITHOUT calling compact_now()
  CommittedBatch b2;
  b2.deltas.push_back(RowDelta{"orders", 1, 1, DeltaOp::kDelete, {}, 1});
  b2.deltas.push_back(RowDelta{"orders", 2, 2, DeltaOp::kUpdate,
                               {RowValue::make_int(2), RowValue::make_double(50.0), RowValue::make_text("upd2")}, 1});
  uint64_t lsn2 = store->enqueue_committed_batch(b2);
  CHECK(store->wait_for_lsn(lsn2, 2000));
  CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == 999);

  // Pre-compaction stream at lsn2 MUST exclude deleted rowid=1 and stale rowid=2!
  auto s2_first = scan_orders(lsn2);
  CHECK(s2_first.rows == 999);
  CHECK(std::fabs(s2_first.sum_amt - 10030.0) < 1e-6);  // 998*10 + 50
  CHECK(s2_first.tag_nulls == 99);  // rowid=1 had NULL tag
  CHECK(s2_first.batches == 2);
  CHECK(s2_first.col0_ptrs[0] != base_col0_ptr);  // filtered L1

  // Zero-double-processing cache hit check: second scan at lsn2 MUST return exact same cached pointer!
  auto s2_second = scan_orders(lsn2);
  CHECK(s2_second.rows == 999);
  CHECK(s2_second.col0_ptrs[0] == s2_first.col0_ptrs[0]);  // 100% zero-copy cache hit!

  // 3. Pure-INSERT batch at lsn3: dirty L1 SegmentEntry is shared, so cached_filtered survives!
  CommittedBatch b3;
  b3.deltas.push_back(RowDelta{"orders", 0, 1001, DeltaOp::kInsert,
                               {RowValue::make_int(1001), RowValue::make_double(25.0), RowValue::make_text("ins1001")}, 1});
  uint64_t lsn3 = store->enqueue_committed_batch(b3);
  CHECK(store->wait_for_lsn(lsn3, 2000));
  CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == 1000);
  auto s3 = scan_orders(lsn3);
  CHECK(s3.rows == 1000);
  CHECK(std::fabs(s3.sum_amt - 10055.0) < 1e-6);
  CHECK(s3.col0_ptrs[0] == s2_first.col0_ptrs[0]);  // L1 cached_filtered survived pure INSERT!

  // 4. Intra-batch delta coalescing:
  //    - UPDATE rowid=3 twice in one batch (latest amt=77.0 must win)
  //    - INSERT rowid=2000 then DELETE rowid=2000 in one batch (must not appear)
  //    - DELETE rowid=4 then INSERT rowid=4 (rowid reuse! amt=88.0 must be live!)
  //    - UPDATE changing rowid 5 -> 5000 (amt=99.0)
  //    - DELETE rowid=1001 (deletes the ONLY row in L0 segment from b3 -> O(1) skip!)
  CommittedBatch b4;
  b4.deltas.push_back(RowDelta{"orders", 3, 3, DeltaOp::kUpdate,
                               {RowValue::make_int(3), RowValue::make_double(66.0), RowValue::make_text("stale")}, 1});
  b4.deltas.push_back(RowDelta{"orders", 3, 3, DeltaOp::kUpdate,
                               {RowValue::make_int(3), RowValue::make_double(77.0), RowValue::make_text("latest3")}, 2});
  b4.deltas.push_back(RowDelta{"orders", 0, 2000, DeltaOp::kInsert,
                               {RowValue::make_int(2000), RowValue::make_double(999.0), RowValue::make_text("ephemeral")}, 3});
  b4.deltas.push_back(RowDelta{"orders", 2000, 2000, DeltaOp::kDelete, {}, 4});
  b4.deltas.push_back(RowDelta{"orders", 4, 4, DeltaOp::kDelete, {}, 5});
  b4.deltas.push_back(RowDelta{"orders", 0, 4, DeltaOp::kInsert,
                               {RowValue::make_int(4), RowValue::make_double(88.0), RowValue::make_text("reused4")}, 6});
  b4.deltas.push_back(RowDelta{"orders", 5, 5000, DeltaOp::kUpdate,
                               {RowValue::make_int(5000), RowValue::make_double(99.0), RowValue::make_text("moved5000")}, 7});
  b4.deltas.push_back(RowDelta{"orders", 1001, 1001, DeltaOp::kDelete, {}, 8});
  uint64_t lsn4 = store->enqueue_committed_batch(b4);
  CHECK(store->wait_for_lsn(lsn4, 2000));
  // Live rows: 1000 - 1 (deleted 1001) = 999.
  // Sum: 10055 - 25 (del 1001) - 10 + 77 (upd 3) - 10 + 88 (del+ins 4) - 10 + 99 (move 5->5000) = 10264.0
  CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == 999);
  auto s4 = scan_orders(lsn4);
  CHECK(s4.rows == 999);
  CHECK(std::fabs(s4.sum_amt - 10264.0) < 1e-6);

  // 5. Multiple cross-batch updates then delete on same rowid (total_live_rows must stay exact)
  CommittedBatch b5;
  b5.deltas.push_back(RowDelta{"orders", 2, 2, DeltaOp::kUpdate,
                               {RowValue::make_int(2), RowValue::make_double(60.0), RowValue::make_text("upd2_v2")}, 1});
  uint64_t lsn5 = store->enqueue_committed_batch(b5);
  CHECK(store->wait_for_lsn(lsn5, 2000));
  CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == 999);
  CommittedBatch b6;
  b6.deltas.push_back(RowDelta{"orders", 2, 2, DeltaOp::kDelete, {}, 1});
  uint64_t lsn6 = store->enqueue_committed_batch(b6);
  CHECK(store->wait_for_lsn(lsn6, 2000));
  CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == 998);
  auto s6 = scan_orders(lsn6);
  CHECK(s6.rows == 998);
  CHECK(std::fabs(s6.sum_amt - (10264.0 - 50.0)) < 1e-6);

  // 6. Compaction + Pinned Historical Snapshot Isolation:
  //    compact_now() replaces latest manifest, yet pin_lsn1 MUST still see exact LSN 1 (1000 rows, 10000.0)!
  store->compact_now("orders");
  CHECK(store->current_manifest()->tables.at("orders")->total_live_rows == 998);
  auto s6_compacted = scan_orders(lsn6);
  CHECK(s6_compacted.rows == 998);
  CHECK(std::fabs(s6_compacted.sum_amt - (10264.0 - 50.0)) < 1e-6);

  auto s1_still_pinned = scan_orders(pin_lsn1.snapshot_lsn());
  CHECK(s1_still_pinned.rows == 1000);
  CHECK(std::fabs(s1_still_pinned.sum_amt - 10000.0) < 1e-6);
  pin_lsn1.release();

  // Fail-closed on unknown/evicted snapshot_lsn
  ArrowArrayStream bad_stream{};
  CHECK(store->export_table_arrow_stream("orders", 999999, &bad_stream) != 0);

  // 7. Cross-segment schema vs physical type coercion (INT64 -> DOUBLE and all-NULL -> TEXT)
  TableSchema coerce_ts;
  coerce_ts.name = "mixed_num";
  coerce_ts.columns = {{"v", ValueType::kNull}, {"note", ValueType::kNull}};
  store->register_table(coerce_ts);
  store->ingest_initial_rows("mixed_num", {1, 2},
                             {{RowValue::make_int(10), RowValue::make_null()},
                              {RowValue::make_int(20), RowValue::make_null()}},
                             100);
  CommittedBatch cb_real;
  cb_real.deltas.push_back(RowDelta{"mixed_num", 0, 3, DeltaOp::kInsert,
                                    {RowValue::make_double(30.5), RowValue::make_text("ok")}, 1});
  uint64_t lsn_real = store->enqueue_committed_batch(cb_real);
  CHECK(store->wait_for_lsn(lsn_real, 2000));
  {
    ArrowArrayStream ms{};
    CHECK(store->export_table_arrow_stream("mixed_num", lsn_real, &ms) == 0);
    ArrowSchema msc{};
    CHECK(ms.get_schema(&ms, &msc) == 0);
    CHECK(msc.children[0]->format[0] == 'g');
    CHECK(msc.children[1]->format[0] == 'u');
    double sum_v = 0.0;
    int64_t total_r = 0;
    int64_t note_nulls = 0;
    while (true) {
      ArrowArray mb{};
      CHECK(ms.get_next(&ms, &mb) == 0);
      if (!mb.release) break;
      CHECK(mb.children[1]->n_buffers == 3);
      const auto* dv = static_cast<const double*>(mb.children[0]->buffers[1]);
      for (int64_t r = 0; r < mb.length; ++r) sum_v += dv[r];
      note_nulls += mb.children[1]->null_count;
      total_r += mb.length;
      mb.release(&mb);
    }
    CHECK(total_r == 3);
    CHECK(std::fabs(sum_v - 60.5) < 1e-6);
    CHECK(note_nulls == 2);
    msc.release(&msc);
    ms.release(&ms);
  }

  // 8. Multi-block (> 32,768 rows) SegmentDeleteMask test (clean block 0 + dirty block 1)
  TableSchema big_ts;
  big_ts.name = "big_tbl";
  big_ts.columns = {{"k", ValueType::kInt64}};
  store->register_table(big_ts);
  constexpr int64_t kBigN = 40000;
  std::vector<int64_t> big_rids(kBigN);
  std::vector<std::vector<RowValue>> big_rows(kBigN);
  for (int64_t i = 0; i < kBigN; ++i) {
    big_rids[static_cast<size_t>(i)] = i + 1;
    big_rows[static_cast<size_t>(i)] = {RowValue::make_int(i + 1)};
  }
  store->ingest_initial_rows("big_tbl", big_rids, big_rows, 200);
  CommittedBatch big_del;
  big_del.deltas.push_back(RowDelta{"big_tbl", 35000, 35000, DeltaOp::kDelete, {}, 1});
  uint64_t big_lsn = store->enqueue_committed_batch(big_del);
  CHECK(store->wait_for_lsn(big_lsn, 2000));
  {
    ArrowArrayStream bs{};
    CHECK(store->export_table_arrow_stream("big_tbl", big_lsn, &bs) == 0);
    int64_t cnt = 0, sum = 0;
    while (true) {
      ArrowArray bb{};
      CHECK(bs.get_next(&bs, &bb) == 0);
      if (!bb.release) break;
      const auto* kv = static_cast<const int64_t*>(bb.children[0]->buffers[1]);
      for (int64_t r = 0; r < bb.length; ++r) sum += kv[r];
      cnt += bb.length;
      bb.release(&bb);
    }
    CHECK(cnt == kBigN - 1);
    CHECK(sum == (kBigN * (kBigN + 1)) / 2 - 35000);
    bs.release(&bs);
  }

  // 9. End-to-end OLAP query through DuckDB plugin BEFORE compact_now()
  {
    std::string db_path = "/tmp/test_ltap_mvcc_precompact.db";
    std::filesystem::remove(db_path);
    std::filesystem::remove(db_path + "-wal");
    std::filesystem::remove(db_path + "-shm");
    auto e2e_store = std::make_shared<LtapStore>();
    RouterConfig rcfg;
    rcfg.min_rows_for_olap = 100;
    rcfg.enable_eqp_index_guard = false;
    LtapConnection conn(db_path, e2e_store, rcfg);
    CHECK(conn.open() == SQLITE_OK);
    std::string err;
    CHECK(conn.load_plugin(build_dir + "/libltap_duckdb.dylib", "{}", err));
    CHECK(conn.exec("CREATE TABLE acct (id INTEGER, amt REAL);") == SQLITE_OK);
    CHECK(conn.exec("BEGIN;") == SQLITE_OK);
    for (int i = 1; i <= 500; ++i) {
      CHECK(conn.exec("INSERT INTO acct VALUES (" + std::to_string(i) + ", 10.0);") == SQLITE_OK);
    }
    CHECK(conn.exec("COMMIT;") == SQLITE_OK);
    CHECK(conn.sync_existing_tables() == SQLITE_OK);

    // Enqueue DELETE + UPDATE directly to Plane 1 WITHOUT compact_now()
    CommittedBatch mut;
    mut.deltas.push_back(RowDelta{"acct", 1, 1, DeltaOp::kDelete, {}, 1});
    mut.deltas.push_back(RowDelta{"acct", 2, 2, DeltaOp::kUpdate,
                                  {RowValue::make_int(2), RowValue::make_double(100.0)}, 1});
    uint64_t mlsn = e2e_store->enqueue_committed_batch(mut);
    CHECK(e2e_store->wait_for_lsn(mlsn, 2000));

    auto st = conn.prepare("SELECT COUNT(*), SUM(amt) FROM acct;");
    CHECK(st->routed_to_olap());
    CHECK(st->step() == SQLITE_ROW);
    CHECK(st->column_int64(0) == 499);
    CHECK(std::fabs(st->column_double(1) - 5080.0) < 1e-6);  // 498*10 + 100
    st.reset();
    conn.close();
    std::filesystem::remove(db_path);
    std::filesystem::remove(db_path + "-wal");
    std::filesystem::remove(db_path + "-shm");
  }
}

void test_native_wal_parity_temp_alias_and_lifetimes(const std::string& build_dir) {
  // 1. MemoryPool overflow guard & LoadedPlugin::load error path (dlerror single-call fix)
  {
    MemoryPool mp(1024 * 1024);
    CHECK(mp.allocate_aligned(SIZE_MAX, kPageAlign) == nullptr);
    CHECK(mp.oom_rejections() == 1);
    LoadedPlugin bad_plugin;
    std::string dl_err;
    CHECK(!bad_plugin.load("/nonexistent/plugin_does_not_exist.dylib", "{}", dl_err));
    CHECK(!dl_err.empty());
  }

  // 2. ArrowArrayStream + ArrowArray outliving LtapStore (shared_ptr<MemoryPool> safety)
  {
    ArrowArrayStream stream{};
    ArrowArray batch{};
    {
      auto temp_store = std::make_shared<LtapStore>();
      TableSchema ts;
      ts.name = "ephem";
      ts.columns = {{"k", ValueType::kInt64}};
      temp_store->register_table(ts);
      temp_store->ingest_initial_rows("ephem", {1, 2, 3},
                                      {{RowValue::make_int(11)}, {RowValue::make_int(22)}, {RowValue::make_int(33)}},
                                      1);
      CHECK(temp_store->export_table_arrow_stream("ephem", 1, &stream) == 0);
      CHECK(stream.get_next(&stream, &batch) == 0);
      CHECK(batch.release != nullptr && batch.length == 3);
    }  // temp_store destroyed here!
    const auto* vals = static_cast<const int64_t*>(batch.children[0]->buffers[1]);
    CHECK(vals[0] == 11 && vals[1] == 22 && vals[2] == 33);
    batch.release(&batch);
    stream.release(&stream);
  }

  // 3. Live SQLite WAL capture (INSERT/UPDATE/DELETE), savepoints, rollback, TEMP shadowing,
  //    explicit `rowid` column alias, and shared-store second connection strict_ryow.
  std::string db_path = "/tmp/test_ltap_wal_parity.db";
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");

  auto store = std::make_shared<LtapStore>();
  RouterConfig cfg;
  cfg.min_rows_for_olap = 50;
  cfg.strict_ryow = true;
  cfg.enable_eqp_index_guard = false;

  LtapConnection conn1(db_path, store, cfg);
  CHECK(conn1.open() == SQLITE_OK);
  std::string err;
  CHECK(conn1.load_plugin(build_dir + "/libltap_duckdb.dylib", "{}", err));

  CHECK(conn1.exec("CREATE TABLE ledger (id INTEGER PRIMARY KEY, amt REAL, note TEXT);") == SQLITE_OK);
  CHECK(conn1.exec("CREATE TABLE ralias (rowid TEXT, v INTEGER);") == SQLITE_OK);
  CHECK(conn1.exec("BEGIN;") == SQLITE_OK);
  for (int i = 1; i <= 100; ++i) {
    CHECK(conn1.exec("INSERT INTO ledger VALUES (" + std::to_string(i) + ", 10.0, 'n" +
                     std::to_string(i) + "');") == SQLITE_OK);
    CHECK(conn1.exec("INSERT INTO ralias VALUES ('r" + std::to_string(i) + "', " +
                     std::to_string(i) + ");") == SQLITE_OK);
  }
  CHECK(conn1.exec("COMMIT;") == SQLITE_OK);
  CHECK(conn1.sync_existing_tables() == SQLITE_OK);

  // Explicit `rowid` column alias must sync via `_rowid_` and accelerate cleanly!
  {
    auto st = conn1.prepare("SELECT COUNT(*), SUM(v) FROM ralias;");
    CHECK(st->routed_to_olap());
    CHECK(st->step() == SQLITE_ROW);
    CHECK(st->column_int64(0) == 100 && st->column_int64(1) == 5050);
  }

  // Live WAL transaction with savepoint rollback + surviving UPDATE/DELETE/INSERT + BLOB/NULL
  CHECK(conn1.exec("BEGIN;") == SQLITE_OK);
  CHECK(conn1.exec("DELETE FROM ledger WHERE id = 1;") == SQLITE_OK);
  CHECK(conn1.exec("UPDATE ledger SET amt = 50.0, note = NULL WHERE id = 2;") == SQLITE_OK);
  CHECK(conn1.exec("SAVEPOINT sp1;") == SQLITE_OK);
  CHECK(conn1.exec("INSERT INTO ledger VALUES (999, 9999.0, 'rolled_back');") == SQLITE_OK);
  CHECK(conn1.exec("ROLLBACK TO sp1;") == SQLITE_OK);
  CHECK(conn1.exec("RELEASE sp1;") == SQLITE_OK);
  CHECK(conn1.exec("INSERT INTO ledger VALUES (101, 25.0, 'new101');") == SQLITE_OK);
  CHECK(conn1.exec("COMMIT;") == SQLITE_OK);

  // Authorizer DDL invalidation + OR FAIL partial-statement invalidation + resync
  {
    std::string err_msg;
    CHECK(conn1.exec("INSERT OR FAIL INTO ledger VALUES (200, 1.0, 'ok'), (2, 1.0, 'dup_pk');", &err_msg) != SQLITE_OK);
    CHECK(!err_msg.empty());
    CHECK(conn1.exec("DELETE FROM ledger WHERE id = 200;") == SQLITE_OK);
    CHECK(conn1.sync_existing_tables() == SQLITE_OK);
  }

  // Expected: 100 - 1 + 1 = 100 rows; sum = 98*10 + 50 + 25 = 1055.0 (BEFORE compact_now!)
  {
    auto st = conn1.prepare("SELECT COUNT(*), SUM(amt) FROM ledger;");
    CHECK(st->routed_to_olap());
    CHECK(st->step() == SQLITE_ROW);
    CHECK(st->column_int64(0) == 100);
    CHECK(std::fabs(st->column_double(1) - 1055.0) < 1e-6);
    CHECK(st->step() == SQLITE_DONE);
    // Exhausted statement stays SQLITE_DONE until reset()
    CHECK(st->step() == SQLITE_DONE);
  }

  // Shared-store second connection with strict_ryow sees conn1's WAL commit immediately
  {
    LtapConnection conn2(db_path, store, cfg);
    CHECK(conn2.open() == SQLITE_OK);
    CHECK(conn2.load_plugin(build_dir + "/libltap_duckdb.dylib", "{}", err));
    {
      auto st2 = conn2.prepare("SELECT COUNT(*), SUM(amt) FROM ledger;");
      CHECK(st2->routed_to_olap());
      CHECK(st2->step() == SQLITE_ROW);
      CHECK(st2->column_int64(0) == 100);
      CHECK(std::fabs(st2->column_double(1) - 1055.0) < 1e-6);
    }
    conn2.close();
  }

  // TEMP table shadowing: prepare before TEMP table exists, create TEMP table, then step -> fallback!
  {
    auto st = conn1.prepare("SELECT COUNT(*), SUM(amt) FROM ledger;");
    CHECK(st->routed_to_olap());
    CHECK(conn1.exec("CREATE TEMP TABLE ledger (id INTEGER, amt REAL);") == SQLITE_OK);
    CHECK(conn1.exec("INSERT INTO temp.ledger VALUES (1, 777.0);") == SQLITE_OK);
    CHECK(st->step() == SQLITE_ROW);
    CHECK(!st->routed_to_olap());
    CHECK(st->fallback_reason() == FallbackReason::kTempSchema);
    CHECK(st->column_int64(0) == 1);
    CHECK(std::fabs(st->column_double(1) - 777.0) < 1e-6);
  }
  CHECK(conn1.exec("DROP TABLE temp.ledger;") == SQLITE_OK);

  // Full transaction rollback must not leak staged deltas into Plane 1
  CHECK(conn1.exec("BEGIN;") == SQLITE_OK);
  CHECK(conn1.exec("DELETE FROM ledger WHERE id = 3;") == SQLITE_OK);
  CHECK(conn1.exec("ROLLBACK;") == SQLITE_OK);
  {
    auto st = conn1.prepare("SELECT COUNT(*), SUM(amt) FROM ledger;");
    CHECK(st->routed_to_olap());
    CHECK(st->step() == SQLITE_ROW);
    CHECK(st->column_int64(0) == 100);
    CHECK(std::fabs(st->column_double(1) - 1055.0) < 1e-6);
  }

  // DataFusion ABA resync regression check (repeated invalidate + sync must never return stale cache)
  std::string df_plugin = "/Users/keshavsingh/Documents/CodingStuff/kairnsdb/plugins/datafusion/target/release/libltap_datafusion.dylib";
  if (std::filesystem::exists(df_plugin)) {
    CHECK(conn1.load_plugin(df_plugin, "{}", err));
    for (int trial = 1; trial <= 5; ++trial) {
      double val = 10.0 * trial;
      CHECK(conn1.exec("UPDATE ledger SET amt = " + std::to_string(val) + ";") == SQLITE_OK);
      store->invalidate_all_tables();
      CHECK(conn1.sync_existing_tables() == SQLITE_OK);
      auto st = conn1.prepare("SELECT SUM(amt) FROM ledger;");
      CHECK(st->routed_to_olap());
      CHECK(st->step() == SQLITE_ROW);
      CHECK(std::fabs(st->column_double(0) - (100.0 * val)) < 1e-6);
    }
  }

  conn1.close();
  std::filesystem::remove(db_path);
  std::filesystem::remove(db_path + "-wal");
  std::filesystem::remove(db_path + "-shm");
}

int main(int argc, char** argv) {
  std::string build_dir = (argc > 1) ? argv[1] : ".";
  test_memory_pool_and_bump_arena();
  test_epoch_based_reclamation();
  test_bitpacking_roundtrip();
  test_three_tier_type_guard_and_router();
  test_savepoint_and_rollback_stack();
  test_mvcc_delete_vector_and_stream(build_dir);
  test_end_to_end_plugin_swap(build_dir + "/libltap_duckdb.dylib", "duckdb");

  std::string df_plugin = "/Users/keshavsingh/Documents/CodingStuff/kairnsdb/plugins/datafusion/target/release/libltap_datafusion.dylib";
  if (std::filesystem::exists(df_plugin)) {
    test_end_to_end_plugin_swap(df_plugin, "datafusion");
  }
  test_route_report_count_distinct_and_null_parity(build_dir);
  test_all_sqlite_features_and_eqp_index_guard(build_dir);
  test_native_wal_parity_temp_alias_and_lifetimes(build_dir);
  test_metal_uma_zero_copy_vs_neon_simd();
  std::cout << "ALL TESTS PASSED (" << g_pass << " assertions)\n";
  return 0;
}
