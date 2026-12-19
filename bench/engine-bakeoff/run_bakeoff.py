#!/usr/bin/env python3
"""
Empirical Bakeoff: Substrait SQL Coverage, OLAP Latency, and HTAP WAL Interference
on Apple M1 Pro comparing:
  1. Stock SQLite (WAL mode, tuned cache/mmap)
  2. DuckDB sqlite_scanner (live on SQLite WAL)
  3. DuckDB over Parquet/Arrow (LTAP Plane 1)
  4. DataFusion (Rust) via Substrait Consumer over Parquet/Arrow
  5. Arrow Acero (C++) via Substrait Consumer over Parquet/Arrow

Outputs structured JSON + Markdown summary table.
"""

import json
import math
import os
import platform
import sqlite3
import statistics
import tempfile
import threading
import time
from pathlib import Path

import datafusion
from datafusion import substrait as df_substrait
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.substrait as pa_substrait

BASE_DIR = Path("/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/engine-bakeoff")
EXT_DIR = BASE_DIR / "duckdb_ext"
DATA_DIR = BASE_DIR / "data_sf025"
SQLITE_DB = DATA_DIR / "tpch_sf025.db"
RESULTS_JSON = BASE_DIR / "bakeoff_results.json"

SCALE_FACTOR = 0.25  # ~1.5M lineitem rows, ~375K orders rows

# 12 SQLite-semantic & relational edge-case queries over TPC-H tables
# designed to stress Substrait coverage beyond standard TPC-H
EDGE_QUERIES = {
    "E01_filter_agg": "SELECT COUNT(*), SUM(l_extendedprice), AVG(l_discount) FROM lineitem WHERE l_quantity < 24 AND l_discount BETWEEN 0.05 AND 0.07",
    "E02_groupby_having": "SELECT l_returnflag, l_linestatus, COUNT(*) AS cnt, SUM(l_quantity) AS sq FROM lineitem GROUP BY l_returnflag, l_linestatus HAVING SUM(l_quantity) > 100000 ORDER BY l_returnflag, l_linestatus",
    "E03_two_way_join": "SELECT o.o_orderpriority, COUNT(*) AS cnt FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey WHERE l.l_commitdate < l.l_receiptdate GROUP BY o.o_orderpriority ORDER BY o.o_orderpriority",
    "E04_left_join_null": "SELECT c.c_mktsegment, COUNT(o.o_orderkey) AS cnt FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey AND o.o_orderstatus = 'F' GROUP BY c.c_mktsegment ORDER BY c.c_mktsegment",
    "E05_count_distinct": "SELECT l_shipmode, COUNT(DISTINCT l_orderkey) AS distinct_orders FROM lineitem GROUP BY l_shipmode ORDER BY l_shipmode",
    "E06_case_when": "SELECT CASE WHEN l_discount > 0.05 THEN 'high' ELSE 'low' END AS bucket, SUM(l_extendedprice * (1.0 - l_discount)) AS rev FROM lineitem GROUP BY 1 ORDER BY 1",
    "E07_string_like": "SELECT COUNT(*) FROM part WHERE p_name LIKE '%green%'",
    "E08_window_rank": "SELECT o_custkey, o_totalprice, ROW_NUMBER() OVER (PARTITION BY o_orderpriority ORDER BY o_totalprice DESC) AS rn FROM orders LIMIT 20",
    "E09_in_subquery": "SELECT COUNT(*) FROM orders WHERE o_custkey IN (SELECT c_custkey FROM customer WHERE c_mktsegment = 'BUILDING')",
    "E10_exists_corr": "SELECT COUNT(*) FROM orders o WHERE EXISTS (SELECT 1 FROM lineitem l WHERE l.l_orderkey = o.o_orderkey AND l.l_commitdate < l.l_receiptdate)",
    "E11_limit_offset": "SELECT l_orderkey, l_extendedprice FROM lineitem ORDER BY l_extendedprice DESC LIMIT 50 OFFSET 10",
    "E12_union_all": "SELECT n_name FROM nation WHERE n_regionkey = 0 UNION ALL SELECT n_name FROM nation WHERE n_regionkey = 1 ORDER BY n_name",
}

TABLES = ["nation", "region", "part", "supplier", "partsupp", "customer", "orders", "lineitem"]


def generate_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    parquet_ready = all((DATA_DIR / f"{t}.parquet").exists() for t in TABLES)
    if parquet_ready and SQLITE_DB.exists():
        print("[setup] Reusing existing TPC-H SF=0.25 Parquet & SQLite files.")
        return

    print(f"[setup] Generating TPC-H SF={SCALE_FACTOR} via DuckDB...")
    con = duckdb.connect()
    con.execute(f"SET extension_directory='{EXT_DIR}'")
    con.execute("LOAD tpch;")
    con.execute("LOAD sqlite;")
    con.execute(f"CALL dbgen(sf={SCALE_FACTOR});")

    for t in TABLES:
        p = DATA_DIR / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{p}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        cnt = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t}: {cnt:,} rows -> {p.name}")

    if SQLITE_DB.exists():
        SQLITE_DB.unlink()
    con.execute(f"ATTACH '{SQLITE_DB}' AS sq (TYPE sqlite);")
    for t in TABLES:
        con.execute(f"CREATE TABLE sq.{t} AS SELECT * FROM {t};")
    con.execute("DETACH sq;")
    con.close()

    # Configure SQLite WAL mode + reasonable OLTP indexes on PKs
    scon = sqlite3.connect(str(SQLITE_DB))
    scon.execute("PRAGMA journal_mode=WAL;")
    scon.execute("PRAGMA synchronous=NORMAL;")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_orders_pk ON orders(o_orderkey);")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_orders_cust ON orders(o_custkey);")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_lineitem_order ON lineitem(l_orderkey);")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_customer_pk ON customer(c_custkey);")
    scon.execute("ANALYZE;")
    scon.close()
    print("[setup] SQLite WAL DB ready with PK/FK indexes.")


def get_tpch_queries():
    con = duckdb.connect()
    con.execute(f"SET extension_directory='{EXT_DIR}'")
    con.execute("LOAD tpch;")
    rows = con.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr").fetchall()
    con.close()
    return {f"Q{nr:02d}": q.strip().rstrip(";") for nr, q in rows}


def load_arrow_tables():
    return {t: pq.read_table(DATA_DIR / f"{t}.parquet") for t in TABLES}


def make_datafusion_ctx(arrow_tables):
    ctx = datafusion.SessionContext()
    for t, tbl in arrow_tables.items():
        ctx.register_record_batches(t, [tbl.to_batches()])
    return ctx


def run_substrait_coverage_and_latency(queries, arrow_tables, warm_runs=3):
    # Setup DuckDB over Parquet/Arrow
    ddb = duckdb.connect()
    ddb.execute(f"SET extension_directory='{EXT_DIR}'")
    for t, tbl in arrow_tables.items():
        ddb.register(t, tbl)

    # Setup DuckDB sqlite_scanner over SQLite WAL
    ddb_sq = duckdb.connect()
    ddb_sq.execute(f"SET extension_directory='{EXT_DIR}'")
    ddb_sq.execute("LOAD sqlite;")
    ddb_sq.execute(f"ATTACH '{SQLITE_DB}' AS sq (TYPE sqlite, READ_ONLY);")
    ddb_sq.execute("USE sq;")

    # Setup Stock SQLite WAL
    scon = sqlite3.connect(str(SQLITE_DB))
    scon.execute("PRAGMA cache_size=-131072;")  # 128 MB cache
    scon.execute("PRAGMA mmap_size=1073741824;")  # 1 GB mmap

    # Setup DataFusion
    df_ctx = make_datafusion_ctx(arrow_tables)

    def acero_table_provider(names, schema=None):
        name = names[-1].lower()
        return arrow_tables[name]

    results = {}
    for qid, sql in queries.items():
        rec = {"sql_len": len(sql)}

        # 1. DuckDB over Arrow (LTAP Plane 1 reference + ground-truth row count)
        try:
            times = []
            gt_rows = None
            for i in range(warm_runs + 1):
                t0 = time.perf_counter()
                res = ddb.execute(sql).fetchall()
                dt = (time.perf_counter() - t0) * 1000.0
                if i > 0:
                    times.append(dt)
                gt_rows = len(res)
            rec["duckdb_arrow"] = {"ok": True, "median_ms": round(statistics.median(times), 2), "rows": gt_rows}
        except Exception as e:
            rec["duckdb_arrow"] = {"ok": False, "err": str(e)[:180]}

        # 2. Compile SQL -> Substrait Protobuf via DataFusion Producer
        substrait_bytes = None
        try:
            t0 = time.perf_counter()
            substrait_bytes = df_substrait.Serde.serialize_bytes(sql, df_ctx)
            compile_ms = (time.perf_counter() - t0) * 1000.0
            rec["substrait_compile"] = {"ok": True, "bytes": len(substrait_bytes), "ms": round(compile_ms, 2)}
        except Exception as e:
            rec["substrait_compile"] = {"ok": False, "err": str(e)[:180]}

        # 3. DataFusion Substrait Consumer
        if substrait_bytes is not None:
            try:
                times = []
                df_rows = None
                for i in range(warm_runs + 1):
                    t0 = time.perf_counter()
                    plan = df_substrait.Serde.deserialize_bytes(substrait_bytes)
                    logical = df_substrait.Consumer.from_substrait_plan(df_ctx, plan)
                    batches = df_ctx.create_dataframe_from_logical_plan(logical).collect()
                    dt = (time.perf_counter() - t0) * 1000.0
                    if i > 0:
                        times.append(dt)
                    df_rows = sum(b.num_rows for b in batches)
                match = rec["duckdb_arrow"].get("ok") and (df_rows == rec["duckdb_arrow"]["rows"])
                rec["datafusion_substrait"] = {
                    "ok": True,
                    "median_ms": round(statistics.median(times), 2),
                    "rows": df_rows,
                    "row_match": match,
                }
            except Exception as e:
                rec["datafusion_substrait"] = {"ok": False, "err": str(e)[:180]}
        else:
            rec["datafusion_substrait"] = {"ok": False, "err": "no_substrait_plan"}

        # 4. Arrow Acero (C++) Substrait Consumer
        if substrait_bytes is not None:
            try:
                times = []
                acero_rows = None
                for i in range(warm_runs + 1):
                    t0 = time.perf_counter()
                    reader = pa_substrait.run_query(substrait_bytes, table_provider=acero_table_provider)
                    tbl = reader.read_all()
                    dt = (time.perf_counter() - t0) * 1000.0
                    if i > 0:
                        times.append(dt)
                    acero_rows = tbl.num_rows
                match = rec["duckdb_arrow"].get("ok") and (acero_rows == rec["duckdb_arrow"]["rows"])
                rec["acero_substrait"] = {
                    "ok": True,
                    "median_ms": round(statistics.median(times), 2),
                    "rows": acero_rows,
                    "row_match": match,
                }
            except Exception as e:
                rec["acero_substrait"] = {"ok": False, "err": str(e)[:180]}
        else:
            rec["acero_substrait"] = {"ok": False, "err": "no_substrait_plan"}

        # 5. DuckDB sqlite_scanner (live on SQLite WAL)
        try:
            times = []
            sq_rows = None
            for i in range(2):  # 1 warmup + 1 timed (slower)
                t0 = time.perf_counter()
                res = ddb_sq.execute(sql).fetchall()
                dt = (time.perf_counter() - t0) * 1000.0
                if i > 0:
                    times.append(dt)
                sq_rows = len(res)
            rec["duckdb_sqlite_scanner"] = {"ok": True, "median_ms": round(times[0], 2), "rows": sq_rows}
        except Exception as e:
            rec["duckdb_sqlite_scanner"] = {"ok": False, "err": str(e)[:180]}

        # 6. Stock SQLite WAL (with 15s timeout guard per query so suite finishes promptly)
        # Only run queries with SQLite-compatible syntax (skip INTERVAL syntax errors gracefully)
        try:
            t0 = time.perf_counter()
            timed_out = False

            def progress_cb():
                nonlocal timed_out
                if (time.perf_counter() - t0) > 15.0:
                    timed_out = True
                    return 1
                return 0

            scon.set_progress_handler(progress_cb, 100000)
            res = scon.execute(sql).fetchall()
            dt = (time.perf_counter() - t0) * 1000.0
            scon.set_progress_handler(None, 0)
            rec["sqlite_wal"] = {"ok": True, "median_ms": round(dt, 2), "rows": len(res)}
        except Exception as e:
            scon.set_progress_handler(None, 0)
            rec["sqlite_wal"] = {
                "ok": False,
                "timeout": timed_out if "timed_out" in locals() else False,
                "err": "TIMEOUT(>15s)" if (locals().get("timed_out")) else str(e)[:140],
            }

        results[qid] = rec
        df_s = f"{rec['datafusion_substrait']['median_ms']}ms" if rec["datafusion_substrait"]["ok"] else "FAIL"
        ac_s = f"{rec['acero_substrait']['median_ms']}ms" if rec["acero_substrait"]["ok"] else "FAIL"
        dd_s = f"{rec['duckdb_arrow']['median_ms']}ms" if rec["duckdb_arrow"]["ok"] else "FAIL"
        ds_s = f"{rec['duckdb_sqlite_scanner']['median_ms']}ms" if rec["duckdb_sqlite_scanner"]["ok"] else "FAIL"
        sq_s = f"{rec['sqlite_wal']['median_ms']}ms" if rec["sqlite_wal"]["ok"] else rec["sqlite_wal"]["err"][:14]
        print(f"{qid:18s} | DuckDB-Arrow: {dd_s:8s} | DF-Sub: {df_s:8s} | Acero-Sub: {ac_s:8s} | Duck-SQLite: {ds_s:8s} | SQLite: {sq_s}")

    ddb.close()
    ddb_sq.close()
    scon.close()
    return results


def run_htap_wal_interference_probe(arrow_tables):
    """
    Controlled HTAP micro-experiment on Apple M1 Pro:
    OLTP writer inserts 4,000 rows in single-row WAL transactions while a concurrent
    OLAP loop runs an analytical aggregation under 3 modes:
      A. Stock SQLite WAL (OLAP on same SQLite DB)
      B. DuckDB sqlite_scanner (OLAP reading live SQLite WAL)
      C. Decoupled LTAP (OLAP reading Arrow/Parquet via DataFusion Substrait; zero SQLite read-marks)
    Measures OLTP p50/p99 latency and peak -wal file size.
    """
    olap_sql = EDGE_QUERIES["E02_groupby_having"]
    df_ctx = make_datafusion_ctx(arrow_tables)
    sub_bytes = df_substrait.Serde.serialize_bytes(olap_sql, df_ctx)

    htap_summary = {}
    for mode in ["pure_oltp", "sqlite_htap", "duckdb_scanner_htap", "ltap_decoupled_htap"]:
        # Use a dedicated copy of a small WAL DB with lineitem (or temp WAL DB)
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "htap.db"
            wal_path = Path(td) / "htap.db-wal"
            c = sqlite3.connect(str(db_path))
            c.execute("PRAGMA journal_mode=WAL;")
            c.execute("PRAGMA synchronous=NORMAL;")
            c.execute("PRAGMA wal_autocheckpoint=100;")
            c.execute("CREATE TABLE kv (id INTEGER PRIMARY KEY, val TEXT);")
            c.execute("CREATE TABLE scan_t (k INTEGER, v REAL, flag TEXT);")
            # Seed 200K rows for scan_t so SQLite OLAP scan takes ~150-300ms
            c.executemany(
                "INSERT INTO scan_t VALUES (?, ?, ?)",
                [(i % 1000, float(i) * 1.1, "A" if i % 2 == 0 else "B") for i in range(200_000)],
            )
            c.commit()
            c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            c.close()

            stop_flag = threading.Event()
            olap_count = [0]
            peak_wal = [0]

            def olap_worker():
                if mode == "sqlite_htap":
                    rc = sqlite3.connect(str(db_path))
                    while not stop_flag.is_set():
                        rc.execute("SELECT flag, COUNT(*), SUM(v) FROM scan_t GROUP BY flag").fetchall()
                        olap_count[0] += 1
                    rc.close()
                elif mode == "duckdb_scanner_htap":
                    dc = duckdb.connect()
                    dc.execute(f"SET extension_directory='{EXT_DIR}'")
                    dc.execute("LOAD sqlite;")
                    dc.execute(f"ATTACH '{db_path}' AS sq (TYPE sqlite, READ_ONLY);")
                    while not stop_flag.is_set():
                        dc.execute("SELECT flag, COUNT(*), SUM(v) FROM sq.scan_t GROUP BY flag").fetchall()
                        olap_count[0] += 1
                    dc.close()
                elif mode == "ltap_decoupled_htap":
                    while not stop_flag.is_set():
                        plan = df_substrait.Serde.deserialize_bytes(sub_bytes)
                        logical = df_substrait.Consumer.from_substrait_plan(df_ctx, plan)
                        df_ctx.create_dataframe_from_logical_plan(logical).collect()
                        olap_count[0] += 1

            t = None
            if mode != "pure_oltp":
                t = threading.Thread(target=olap_worker, daemon=True)
                t.start()
                time.sleep(0.05)

            wcon = sqlite3.connect(str(db_path), timeout=30.0)
            wcon.execute("PRAGMA journal_mode=WAL;")
            wcon.execute("PRAGMA synchronous=NORMAL;")
            wcon.execute("PRAGMA wal_autocheckpoint=100;")
            latencies_us = []
            payload = "x" * 256
            for i in range(2000):
                t0 = time.perf_counter()
                wcon.execute("INSERT INTO kv VALUES (?, ?)", (i, payload))
                wcon.commit()
                latencies_us.append((time.perf_counter() - t0) * 1e6)
                if i % 50 == 0 and wal_path.exists():
                    sz = wal_path.stat().st_size
                    if sz > peak_wal[0]:
                        peak_wal[0] = sz
            stop_flag.set()
            if t is not None:
                t.join(timeout=5.0)
            wcon.close()

            latencies_us.sort()
            p50 = latencies_us[int(0.50 * len(latencies_us))]
            p99 = latencies_us[int(0.99 * len(latencies_us))]
            htap_summary[mode] = {
                "oltp_txns": len(latencies_us),
                "oltp_p50_us": round(p50, 1),
                "oltp_p99_us": round(p99, 1),
                "peak_wal_kb": round(peak_wal[0] / 1024.0, 1),
                "olap_queries_completed": olap_count[0],
            }
            print(f"[HTAP {mode:20s}] OLTP p50={p50:6.1f}us p99={p99:7.1f}us | peak WAL={peak_wal[0]/1024.0:7.1f} KB | OLAP done={olap_count[0]}")
    return htap_summary


def main():
    generate_dataset()
    arrow_tables = load_arrow_tables()

    tpch = get_tpch_queries()
    all_queries = {}
    all_queries.update(tpch)
    all_queries.update(EDGE_QUERIES)

    print("\n=== Running 34-Query Substrait Coverage & Latency Bakeoff (SF=0.25) ===")
    q_results = run_substrait_coverage_and_latency(all_queries, arrow_tables, warm_runs=3)

    # Aggregate coverage & geomean stats
    tpch_keys = list(tpch.keys())
    edge_keys = list(EDGE_QUERIES.keys())

    def summarize(keys):
        out = {}
        for eng in ["duckdb_arrow", "datafusion_substrait", "acero_substrait", "duckdb_sqlite_scanner", "sqlite_wal"]:
            passed = [k for k in keys if q_results[k][eng].get("ok")]
            matched = [k for k in passed if q_results[k][eng].get("row_match", True)]
            times = [q_results[k][eng]["median_ms"] for k in passed if q_results[k][eng]["median_ms"] > 0]
            geomean = math.exp(sum(math.log(x) for x in times) / len(times)) if times else None
            out[eng] = {
                "passed": len(passed),
                "total": len(keys),
                "row_matched": len(matched),
                "geomean_ms": round(geomean, 2) if geomean else None,
            }
        return out

    summary_tpch = summarize(tpch_keys)
    summary_edge = summarize(edge_keys)
    summary_all = summarize(list(all_queries.keys()))

    print("\n=== Running HTAP WAL Interference Probe ===")
    htap = run_htap_wal_interference_probe(arrow_tables)

    payload = {
        "env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "duckdb": duckdb.__version__,
            "pyarrow": pa.__version__,
            "datafusion": datafusion.__version__,
            "sqlite3": sqlite3.sqlite_version,
            "scale_factor": SCALE_FACTOR,
        },
        "summary_tpch_22": summary_tpch,
        "summary_edge_12": summary_edge,
        "summary_all_34": summary_all,
        "htap_probe": htap,
        "per_query": q_results,
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n=== SUMMARY (ALL 34 QUERIES) ===")
    print(json.dumps(summary_all, indent=2))
    print(f"Saved full results to {RESULTS_JSON}")


if __name__ == "__main__":
    main()
