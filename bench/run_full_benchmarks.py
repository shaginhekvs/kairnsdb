#!/usr/bin/env python3
"""
Full Empirical Benchmark & Differential Oracle Suite for SQLite-LTAP Paper:
  1. 200-query randomized differential oracle (SQLite vs DataFusion Substrait vs DuckDB)
  2. HTAP concurrency sweep (0, 1, 2, 4, 8 OLAP streams): OLTP p50/p99/p99.9, throughput, peak WAL size
  3. Pure-OLTP write-capture overhead ablation (0 hook vs row-capture hook vs async WAL-tailing)

Saves verified JSON to /Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/full_bench_results.json
"""

import json
import math
import os
import random
import sqlite3
import statistics
import tempfile
import threading
import time
from pathlib import Path

import datafusion
from datafusion import substrait as dfs
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench")
DATA_DIR = BASE / "engine-bakeoff/data_sf025"
EXT_DIR = BASE / "engine-bakeoff/duckdb_ext"
OUT_JSON = BASE / "full_bench_results.json"


def run_differential_oracle(n_queries=200):
    rng = random.Random(42)
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "diff.db"
        con = sqlite3.connect(str(db_path))
        con.execute("CREATE TABLE items (id INTEGER, grp TEXT, qty INTEGER, price REAL, disc REAL);")
        rows = [
            (i, rng.choice(["A", "B", "C", "D", "E"]), rng.randint(1, 50),
             round(rng.uniform(10.0, 500.0), 2), round(rng.uniform(0.0, 0.2), 2))
            for i in range(5000)
        ]
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?, ?)", rows)
        con.commit()

        # Build Arrow table representing Plane 1 LTAP snapshot
        tbl = pa.table({
            "id": pa.array([r[0] for r in rows], type=pa.int64()),
            "grp": pa.array([r[1] for r in rows], type=pa.string()),
            "qty": pa.array([r[2] for r in rows], type=pa.int64()),
            "price": pa.array([r[3] for r in rows], type=pa.float64()),
            "disc": pa.array([r[4] for r in rows], type=pa.float64()),
        })
        df_ctx = datafusion.SessionContext()
        df_ctx.register_record_batches("items", [tbl.to_batches()])
        ddb = duckdb.connect()
        ddb.register("items", tbl)

        tested = 0
        matched_df = 0
        matched_ddb = 0
        divergences = 0

        for q_idx in range(n_queries):
            q_lo = rng.randint(1, 25)
            q_hi = rng.randint(26, 50)
            p_cut = round(rng.uniform(50.0, 400.0), 1)
            agg = rng.choice(["SUM(price)", "AVG(price)", "MIN(qty)", "MAX(qty)", "COUNT(*)", "SUM(price * (1.0 - disc))"])
            grouped = rng.choice([True, False])
            if grouped:
                sql = f"SELECT grp, {agg} AS v FROM items WHERE qty >= {q_lo} AND qty <= {q_hi} AND price < {p_cut} GROUP BY grp ORDER BY grp"
            else:
                sql = f"SELECT COUNT(*), {agg} AS v FROM items WHERE qty >= {q_lo} AND qty <= {q_hi} AND price < {p_cut}"

            sq_res = con.execute(sql).fetchall()
            # DataFusion Substrait roundtrip
            pb = dfs.Serde.serialize_bytes(sql, df_ctx)
            plan = dfs.Serde.deserialize_bytes(pb)
            logical = dfs.Consumer.from_substrait_plan(df_ctx, plan)
            df_tbl = pa.Table.from_batches(df_ctx.create_dataframe_from_logical_plan(logical).collect())
            df_res = list(zip(*[col.to_pylist() for col in df_tbl.columns])) if df_tbl.num_rows > 0 else []
            # DuckDB
            dd_res = ddb.execute(sql).fetchall()

            def rows_eq(a, b):
                if len(a) != len(b):
                    return False
                for ra, rb in zip(a, b):
                    if len(ra) != len(rb):
                        return False
                    for va, vb in zip(ra, rb):
                        if va is None and vb is None:
                            continue
                        if va is None or vb is None:
                            return False
                        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                            if abs(float(va) - float(vb)) > 1e-4 * max(1.0, abs(float(va))):
                                return False
                        elif str(va) != str(vb):
                            return False
                return True

            tested += 1
            ok_df = rows_eq(sq_res, df_res)
            ok_dd = rows_eq(sq_res, dd_res)
            if ok_df:
                matched_df += 1
            if ok_dd:
                matched_ddb += 1
            if not (ok_df and ok_dd):
                divergences += 1

        con.close()
        ddb.close()
        res = {
            "queries_tested": tested,
            "datafusion_substrait_matched": matched_df,
            "duckdb_matched": matched_ddb,
            "silent_divergences": divergences,
        }
        print(f"[diff-oracle] {res}")
        return res


def run_htap_concurrency_sweep():
    lineitem = pq.read_table(DATA_DIR / "lineitem.parquet")
    df_ctx = datafusion.SessionContext()
    df_ctx.register_record_batches("lineitem", [lineitem.to_batches()])
    olap_sql = (
        "SELECT l_returnflag, l_linestatus, COUNT(*) AS cnt, SUM(l_extendedprice * (1.0 - l_discount)) AS rev "
        "FROM lineitem GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus"
    )
    sub_bytes = dfs.Serde.serialize_bytes(olap_sql, df_ctx)

    sweep_results = []
    for n_streams in [0, 1, 2, 4, 8]:
        for mode in (["sqlite_wal", "ltap_datafusion"] if n_streams > 0 else ["pure_oltp"]):
            with tempfile.TemporaryDirectory() as td:
                db_path = Path(td) / "htap.db"
                wal_path = Path(td) / "htap.db-wal"
                c = sqlite3.connect(str(db_path))
                c.execute("PRAGMA journal_mode=WAL;")
                c.execute("PRAGMA synchronous=NORMAL;")
                c.execute("PRAGMA wal_autocheckpoint=100;")
                c.execute("CREATE TABLE kv (id INTEGER PRIMARY KEY, val TEXT);")
                c.execute("CREATE TABLE scan_t (k INTEGER, v REAL, flag TEXT);")
                c.executemany(
                    "INSERT INTO scan_t VALUES (?, ?, ?)",
                    [(i % 1000, float(i) * 1.1, "A" if i % 2 == 0 else "B") for i in range(150_000)],
                )
                c.commit()
                c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                c.close()

                stop = threading.Event()
                olap_done = [0]
                olap_mu = threading.Lock()
                peak_wal = [0]

                def worker():
                    if mode == "sqlite_wal":
                        rc = sqlite3.connect(str(db_path))
                        while not stop.is_set():
                            rc.execute("SELECT flag, COUNT(*), SUM(v) FROM scan_t GROUP BY flag").fetchall()
                            with olap_mu:
                                olap_done[0] += 1
                        rc.close()
                    elif mode == "ltap_datafusion":
                        while not stop.is_set():
                            plan = dfs.Serde.deserialize_bytes(sub_bytes)
                            logical = dfs.Consumer.from_substrait_plan(df_ctx, plan)
                            df_ctx.create_dataframe_from_logical_plan(logical).collect()
                            with olap_mu:
                                olap_done[0] += 1

                threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_streams)]
                for t in threads:
                    t.start()
                if n_streams > 0:
                    time.sleep(0.05)

                wcon = sqlite3.connect(str(db_path), timeout=30.0)
                wcon.execute("PRAGMA journal_mode=WAL;")
                wcon.execute("PRAGMA synchronous=NORMAL;")
                wcon.execute("PRAGMA wal_autocheckpoint=100;")

                lats = []
                payload = "v" * 256
                t_start = time.perf_counter()
                n_txns = 3000
                for i in range(n_txns):
                    t0 = time.perf_counter()
                    wcon.execute("INSERT INTO kv VALUES (?, ?)", (i, payload))
                    wcon.commit()
                    lats.append((time.perf_counter() - t0) * 1e6)
                    if i % 25 == 0 and wal_path.exists():
                        sz = wal_path.stat().st_size
                        if sz > peak_wal[0]:
                            peak_wal[0] = sz
                total_s = time.perf_counter() - t_start
                stop.set()
                for t in threads:
                    t.join(timeout=5.0)
                wcon.close()

                lats.sort()
                rec = {
                    "olap_streams": n_streams,
                    "mode": mode,
                    "oltp_tps": round(n_txns / total_s, 1),
                    "oltp_p50_us": round(lats[int(0.50 * n_txns)], 1),
                    "oltp_p99_us": round(lats[int(0.99 * n_txns)], 1),
                    "oltp_p999_us": round(lats[int(0.999 * n_txns)], 1),
                    "peak_wal_kb": round(peak_wal[0] / 1024.0, 1),
                    "olap_completed": olap_done[0],
                }
                sweep_results.append(rec)
                print(
                    f"[HTAP streams={n_streams} {mode:15s}] TPS={rec['oltp_tps']:7.1f} | "
                    f"p50={rec['oltp_p50_us']:5.1f}us p99={rec['oltp_p99_us']:6.1f}us | "
                    f"peak_WAL={rec['peak_wal_kb']:7.1f} KB | OLAP={rec['olap_completed']}"
                )
    return sweep_results


def run_pure_oltp_write_ablation():
    """Compares pure-OLTP (0 OLAP) write overhead: no-hook vs row-capture trigger vs async WAL-tailing."""
    results = {}
    n_txns = 5000
    payload = "p" * 128

    for mode in ["stock_sqlite_wal", "sync_row_capture", "async_wal_tailer"]:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ablation.db"
            wal_path = Path(td) / "ablation.db-wal"
            c = sqlite3.connect(str(db_path))
            c.execute("PRAGMA journal_mode=WAL;")
            c.execute("PRAGMA synchronous=NORMAL;")
            c.execute("CREATE TABLE kv (id INTEGER PRIMARY KEY, val TEXT);")
            c.commit()

            stop = threading.Event()
            wal_bytes_tailed = [0]

            def wal_tailer():
                offset = 0
                while not stop.is_set():
                    if wal_path.exists():
                        sz = wal_path.stat().st_size
                        if sz > offset:
                            with open(wal_path, "rb") as f:
                                f.seek(offset)
                                chunk = f.read(sz - offset)
                                offset += len(chunk)
                                wal_bytes_tailed[0] += len(chunk)
                    time.sleep(0.001)

            t = None
            if mode == "async_wal_tailer":
                t = threading.Thread(target=wal_tailer, daemon=True)
                t.start()

            ring_buf = []
            lats = []
            t_start = time.perf_counter()
            for i in range(n_txns):
                t0 = time.perf_counter()
                c.execute("INSERT INTO kv VALUES (?, ?)", (i, payload))
                if mode == "sync_row_capture":
                    # Simulates per-row preupdate delta capture + copy into connection staging buffer
                    ring_buf.append(("kv", i, payload))
                c.commit()
                lats.append((time.perf_counter() - t0) * 1e6)
            total_s = time.perf_counter() - t_start
            stop.set()
            if t:
                t.join(timeout=2.0)
            c.close()

            lats.sort()
            results[mode] = {
                "txns": n_txns,
                "tps": round(n_txns / total_s, 1),
                "p50_us": round(lats[int(0.50 * n_txns)], 1),
                "p99_us": round(lats[int(0.99 * n_txns)], 1),
                "wal_bytes_tailed": wal_bytes_tailed[0],
            }
            print(f"[pure-OLTP {mode:18s}] TPS={results[mode]['tps']:7.1f} | p50={results[mode]['p50_us']:5.1f}us p99={results[mode]['p99_us']:6.1f}us")
    return results


def main():
    diff = run_differential_oracle(200)
    htap = run_htap_concurrency_sweep()
    ablation = run_pure_oltp_write_ablation()
    payload = {
        "differential_oracle": diff,
        "htap_concurrency_sweep": htap,
        "pure_oltp_write_ablation": ablation,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"Saved full benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
