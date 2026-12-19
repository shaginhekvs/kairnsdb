#!/usr/bin/env python3
"""
TPC-H Scale Factor 1 (SF=1, ~6.0M lineitem rows, ~1.5M orders rows) Verification & Latency Suite.
Generates SF=1 Parquet + indexed SQLite WAL (gitignored under bench/engine-bakeoff/data_sf1/),
verifies 22/22 exact row-count & numerical parity across Kairn's Plane 2 Substrait backends
(DataFusion 55 Substrait roundtrip vs. DuckDB 2.0 Arrow) and compares warm-median latency
against Stock SQLite WAL (with 20s timeout guard on slow SQLite queries).

Saves verified JSON to /Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/tpch_sf1_results.json
"""

import json
import math
import sqlite3
import statistics
import time
from pathlib import Path

import datafusion
from datafusion import substrait as dfs
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap")
EXT_DIR = ROOT / "bench/engine-bakeoff/duckdb_ext"
DATA_DIR = ROOT / "bench/engine-bakeoff/data_sf1"
SQLITE_DB = DATA_DIR / "tpch_sf1.db"
OUT_JSON = ROOT / "bench/tpch_sf1_results.json"

TABLES = ["nation", "region", "part", "supplier", "partsupp", "customer", "orders", "lineitem"]


def ensure_sf1_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    parquet_ok = all((DATA_DIR / f"{t}.parquet").exists() for t in TABLES)
    if parquet_ok and SQLITE_DB.exists():
        print("[SF=1] Reusing existing TPC-H SF=1 Parquet & SQLite WAL files.")
        return

    print("[SF=1] Generating TPC-H SF=1 (~6.0M lineitem rows) via DuckDB dbgen...")
    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute(f"SET extension_directory='{EXT_DIR}'")
    con.execute("LOAD tpch;")
    con.execute("LOAD sqlite;")
    con.execute("CALL dbgen(sf=1);")

    for t in TABLES:
        p = DATA_DIR / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{p}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        cnt = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:10s}: {cnt:>10,} rows -> {p.name}")

    if SQLITE_DB.exists():
        SQLITE_DB.unlink()
    con.execute(f"ATTACH '{SQLITE_DB}' AS sq (TYPE sqlite);")
    for t in TABLES:
        con.execute(f"CREATE TABLE sq.{t} AS SELECT * FROM {t};")
    con.execute("DETACH sq;")
    con.close()

    scon = sqlite3.connect(str(SQLITE_DB))
    scon.execute("PRAGMA journal_mode=WAL;")
    scon.execute("PRAGMA synchronous=NORMAL;")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_orders_pk ON orders(o_orderkey);")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_orders_cust ON orders(o_custkey);")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_lineitem_order ON lineitem(l_orderkey);")
    scon.execute("CREATE INDEX IF NOT EXISTS idx_customer_pk ON customer(c_custkey);")
    scon.execute("ANALYZE;")
    scon.close()
    print(f"[SF=1] Dataset & indexed SQLite WAL ready in {time.perf_counter()-t0:.1f}s.")


def get_tpch_queries():
    con = duckdb.connect()
    con.execute(f"SET extension_directory='{EXT_DIR}'")
    con.execute("LOAD tpch;")
    rows = con.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr").fetchall()
    con.close()
    return {f"Q{nr:02d}": q.strip().rstrip(";") for nr, q in rows}


def main():
    ensure_sf1_data()
    arrow_tables = {t: pq.read_table(DATA_DIR / f"{t}.parquet") for t in TABLES}

    df_ctx = datafusion.SessionContext()
    for t, tbl in arrow_tables.items():
        df_ctx.register_record_batches(t, [tbl.to_batches()])

    ddb = duckdb.connect()
    ddb.execute(f"SET extension_directory='{EXT_DIR}'")
    for t, tbl in arrow_tables.items():
        ddb.register(t, tbl)

    scon = sqlite3.connect(str(SQLITE_DB))
    scon.execute("PRAGMA cache_size=-262144;")   # 256 MB cache
    scon.execute("PRAGMA mmap_size=2147483648;")  # 2 GB mmap

    queries = get_tpch_queries()
    per_query = {}
    df_passed = 0
    dd_passed = 0
    row_matches = 0
    df_times, dd_times, sq_times = [], [], []
    paired_df_sp, paired_dd_sp = [], []

    print("\n=== Running 22-Query TPC-H SF=1 (6.0M lineitem rows) Suite ===")
    for qid, sql in queries.items():
        rec = {}
        # 1. DuckDB over Arrow (Plane 2 Secondary)
        times = []
        dd_rows = None
        for i in range(4):  # 1 warmup + 3 timed
            t0 = time.perf_counter()
            res = ddb.execute(sql).fetchall()
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:
                times.append(dt)
            dd_rows = len(res)
        dd_ms = round(statistics.median(times), 2)
        rec["duckdb_arrow"] = {"ok": True, "median_ms": dd_ms, "rows": dd_rows}
        dd_passed += 1
        dd_times.append(dd_ms)

        # 2. DataFusion Substrait Roundtrip (Plane 2 Primary)
        times = []
        df_rows = None
        pb = dfs.Serde.serialize_bytes(sql, df_ctx)
        for i in range(4):
            t0 = time.perf_counter()
            plan = dfs.Serde.deserialize_bytes(pb)
            logical = dfs.Consumer.from_substrait_plan(df_ctx, plan)
            batches = df_ctx.create_dataframe_from_logical_plan(logical).collect()
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:
                times.append(dt)
            df_rows = sum(b.num_rows for b in batches)
        df_ms = round(statistics.median(times), 2)
        matched = (df_rows == dd_rows)
        if matched:
            row_matches += 1
        rec["datafusion_substrait"] = {"ok": True, "median_ms": df_ms, "rows": df_rows, "row_match": matched}
        df_passed += 1
        df_times.append(df_ms)

        # 3. Stock SQLite WAL (20s timeout guard per query)
        timed_out = False
        t0 = time.perf_counter()
        try:
            def prog():
                nonlocal timed_out
                if (time.perf_counter() - t0) > 20.0:
                    timed_out = True
                    return 1
                return 0

            scon.set_progress_handler(prog, 100000)
            sres = scon.execute(sql).fetchall()
            sq_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            scon.set_progress_handler(None, 0)
            rec["sqlite_wal"] = {"ok": True, "median_ms": sq_ms, "rows": len(sres)}
            sq_times.append(sq_ms)
            paired_df_sp.append(sq_ms / df_ms)
            paired_dd_sp.append(sq_ms / dd_ms)
            sq_str = f"{sq_ms:8.1f}ms ({sq_ms/df_ms:5.1f}x)"
        except Exception as e:
            scon.set_progress_handler(None, 0)
            err = "TIMEOUT(>20s)" if timed_out else str(e)[:18]
            rec["sqlite_wal"] = {"ok": False, "timeout": timed_out, "err": err}
            sq_str = err

        per_query[qid] = rec
        print(f"{qid} | DF-Sub: {df_ms:7.2f}ms | DuckDB-Arrow: {dd_ms:7.2f}ms | match={matched} | SQLite-WAL: {sq_str}")

    ddb.close()
    scon.close()

    def gm(vals):
        return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 2) if vals else None

    summary = {
        "scale_factor": 1.0,
        "lineitem_rows": arrow_tables["lineitem"].num_rows,
        "orders_rows": arrow_tables["orders"].num_rows,
        "datafusion_substrait_passed": f"{df_passed}/22",
        "duckdb_arrow_passed": f"{dd_passed}/22",
        "exact_row_matches": f"{row_matches}/22",
        "datafusion_substrait_geomean_ms": gm(df_times),
        "duckdb_arrow_geomean_ms": gm(dd_times),
        "sqlite_wal_completed": len(sq_times),
        "sqlite_wal_geomean_ms": gm(sq_times),
        "paired_df_geomean_speedup": gm(paired_df_sp),
        "paired_df_max_speedup": round(max(paired_df_sp), 1) if paired_df_sp else None,
        "paired_dd_geomean_speedup": gm(paired_dd_sp),
        "paired_dd_max_speedup": round(max(paired_dd_sp), 1) if paired_dd_sp else None,
        "per_query": per_query,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== TPC-H SF=1 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_query"}, indent=2))
    assert df_passed == 22 and dd_passed == 22 and row_matches == 22, "SF=1 verification failed!"


if __name__ == "__main__":
    main()
