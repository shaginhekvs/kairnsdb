#!/usr/bin/env python3
"""
CH-benCHmark (Cole et al., DBTest 2011) HTAP Evaluation on Apple Silicon (M1 Pro).
Evaluates authentic TPC-C OLTP transactions (New-Order, Payment, Order-Status) running
concurrently with 0..8 streams of CH-benCHmark analytical queries (Q01, Q03, Q05, Q06,
Q07, Q08, Q10, Q12, Q14, Q18) comparing Stock SQLite WAL vs. Kairn (DataFusion Substrait
and DuckDB Arrow decoupled snapshots).
"""
import json
import math
import os
import random
import sqlite3
import statistics
import threading
import time

import datafusion
from datafusion import substrait as df_substrait
import duckdb
import numpy as np
import pyarrow as pa

DB_PATH = "/tmp/kairn_ch_benchmark.db"
OUT_JSON = "/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/ch_benchmark_results.json"

NUM_WAREHOUSES = 20          # 600,000 order_line rows, 60K orders, 60K customers, 200K stock
NUM_ITEMS = 10_000
NUM_SUPPLIERS = 1_000
DURATION_SEC = 8.0

# 10 authentic CH-benCHmark analytical queries adapted to SQLite/DataFusion/DuckDB common SQL
CH_QUERIES = {
    "CH-Q01": """
        SELECT ol_number,
               SUM(ol_quantity) AS sum_qty,
               SUM(ol_amount) AS sum_amount,
               AVG(ol_quantity) AS avg_qty,
               AVG(ol_amount) AS avg_amount,
               COUNT(*) AS count_order
        FROM order_line
        WHERE ol_delivery_d > 20200101
        GROUP BY ol_number
        ORDER BY ol_number
    """,
    "CH-Q03": """
        SELECT ol_o_id, ol_w_id, ol_d_id,
               SUM(ol_amount) AS revenue,
               o_entry_d
        FROM customer
        JOIN orders ON c_id = o_c_id AND c_w_id = o_w_id AND c_d_id = o_d_id
        JOIN order_line ON ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id
        WHERE c_state LIKE 'A%'
          AND o_entry_d > 20220101
        GROUP BY ol_o_id, ol_w_id, ol_d_id, o_entry_d
        ORDER BY revenue DESC, o_entry_d
        LIMIT 20
    """,
    "CH-Q05": """
        SELECT n_name,
               SUM(ol_amount) AS revenue
        FROM customer
        JOIN orders ON c_id = o_c_id AND c_w_id = o_w_id AND c_d_id = o_d_id
        JOIN order_line ON ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id
        JOIN stock ON ol_i_id = s_i_id AND ol_supply_w_id = s_w_id
        JOIN supplier ON s_su_suppkey = su_suppkey
        JOIN nation ON su_nationkey = n_nationkey AND c_nationkey = n_nationkey
        JOIN region ON n_regionkey = r_regionkey
        WHERE r_name = 'EUROPE'
          AND o_entry_d >= 20210101
        GROUP BY n_name
        ORDER BY revenue DESC
    """,
    "CH-Q06": """
        SELECT SUM(ol_amount) AS revenue
        FROM order_line
        WHERE ol_delivery_d >= 20210101
          AND ol_delivery_d < 20240101
          AND ol_quantity BETWEEN 1 AND 10
    """,
    "CH-Q07": """
        SELECT su_nationkey, c_nationkey,
               SUM(ol_amount) AS revenue
        FROM supplier
        JOIN stock ON su_suppkey = s_su_suppkey
        JOIN order_line ON s_i_id = ol_i_id AND s_w_id = ol_supply_w_id
        JOIN orders ON ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id
        JOIN customer ON o_c_id = c_id AND o_w_id = c_w_id AND o_d_id = c_d_id
        WHERE ol_delivery_d BETWEEN 20210101 AND 20240101
          AND ((su_nationkey = 1 AND c_nationkey = 2) OR (su_nationkey = 2 AND c_nationkey = 1))
        GROUP BY su_nationkey, c_nationkey
        ORDER BY su_nationkey, c_nationkey
    """,
    "CH-Q08": """
        SELECT o_entry_year,
               SUM(CASE WHEN n_name = 'GERMANY' THEN ol_amount ELSE 0.0 END) / SUM(ol_amount) AS mkt_share
        FROM item
        JOIN order_line ON i_id = ol_i_id
        JOIN orders ON ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id
        JOIN stock ON ol_i_id = s_i_id AND ol_supply_w_id = s_w_id
        JOIN supplier ON s_su_suppkey = su_suppkey
        JOIN nation ON su_nationkey = n_nationkey
        WHERE i_data LIKE '%b'
          AND o_entry_year BETWEEN 2021 AND 2024
        GROUP BY o_entry_year
        ORDER BY o_entry_year
    """,
    "CH-Q10": """
        SELECT c_id, c_last, SUM(ol_amount) AS revenue, c_city
        FROM customer
        JOIN orders ON c_id = o_c_id AND c_w_id = o_w_id AND c_d_id = o_d_id
        JOIN order_line ON ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id
        WHERE o_entry_d >= 20220101
          AND o_entry_d <= ol_delivery_d
        GROUP BY c_id, c_last, c_city
        ORDER BY revenue DESC, c_id
        LIMIT 20
    """,
    "CH-Q12": """
        SELECT o_ol_cnt,
               SUM(CASE WHEN o_carrier_id = 1 OR o_carrier_id = 2 THEN 1 ELSE 0 END) AS high_line_count,
               SUM(CASE WHEN o_carrier_id <> 1 AND o_carrier_id <> 2 THEN 1 ELSE 0 END) AS low_line_count
        FROM orders
        JOIN order_line ON o_w_id = ol_w_id AND o_d_id = ol_d_id AND o_id = ol_o_id
        WHERE o_entry_d <= ol_delivery_d
          AND ol_delivery_d < 20250101
        GROUP BY o_ol_cnt
        ORDER BY o_ol_cnt
    """,
    "CH-Q14": """
        SELECT 100.0 * SUM(CASE WHEN i_data LIKE 'PR%' THEN ol_amount ELSE 0.0 END)
               / (1.0 + SUM(ol_amount)) AS promo_revenue
        FROM order_line
        JOIN item ON ol_i_id = i_id
        WHERE ol_delivery_d >= 20220101
          AND ol_delivery_d < 20240101
    """,
    "CH-Q18": """
        SELECT c_last, c_id, o_id, o_entry_d, o_ol_cnt, SUM(ol_amount) AS total_amount
        FROM customer
        JOIN orders ON c_id = o_c_id AND c_w_id = o_w_id AND c_d_id = o_d_id
        JOIN order_line ON ol_w_id = o_w_id AND ol_d_id = o_d_id AND ol_o_id = o_id
        GROUP BY o_id, o_w_id, o_d_id, c_id, c_last, o_entry_d, o_ol_cnt
        HAVING SUM(ol_amount) > 2500.0
        ORDER BY total_amount DESC, o_entry_d, o_id
        LIMIT 20
    """,
}


def build_ch_dataset():
    rng = np.random.default_rng(2026)

    regions = pa.table({
        "r_regionkey": pa.array([0, 1, 2, 3, 4], type=pa.int64()),
        "r_name": pa.array(["AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"]),
    })

    nations_list = [
        (0, "ALGERIA", 0), (1, "GERMANY", 3), (2, "FRANCE", 3), (3, "UNITED STATES", 1),
        (4, "JAPAN", 2), (5, "INDIA", 2), (6, "UNITED KINGDOM", 3), (7, "BRAZIL", 1),
        (8, "CANADA", 1), (9, "ITALY", 3), (10, "EGYPT", 4), (11, "KENYA", 0),
    ]
    nations = pa.table({
        "n_nationkey": pa.array([x[0] for x in nations_list], type=pa.int64()),
        "n_name": pa.array([x[1] for x in nations_list]),
        "n_regionkey": pa.array([x[2] for x in nations_list], type=pa.int64()),
    })

    su_keys = np.arange(1, NUM_SUPPLIERS + 1, dtype=np.int64)
    suppliers = pa.table({
        "su_suppkey": pa.array(su_keys),
        "su_name": pa.array([f"Supplier#{k:05d}" for k in su_keys]),
        "su_nationkey": pa.array(rng.integers(0, len(nations_list), size=NUM_SUPPLIERS, dtype=np.int64)),
    })

    i_ids = np.arange(1, NUM_ITEMS + 1, dtype=np.int64)
    i_data_vals = [
        ("PR_PROMO_" + str(k)) if (k % 7 == 0) else (f"item_data_{k}b" if (k % 5 == 0) else f"item_data_{k}")
        for k in i_ids
    ]
    items = pa.table({
        "i_id": pa.array(i_ids),
        "i_name": pa.array([f"Item#{k:05d}" for k in i_ids]),
        "i_price": pa.array(np.round(rng.uniform(5.0, 250.0, size=NUM_ITEMS), 2)),
        "i_data": pa.array(i_data_vals),
    })

    # Warehouses & Districts
    w_ids = np.arange(1, NUM_WAREHOUSES + 1, dtype=np.int64)
    warehouses = pa.table({
        "w_id": pa.array(w_ids),
        "w_ytd": pa.array(np.full(NUM_WAREHOUSES, 300000.0)),
    })

    # Customers: 3,000 per warehouse -> 60,000 rows
    c_per_w = 3_000
    n_cust = NUM_WAREHOUSES * c_per_w
    c_w = np.repeat(w_ids, c_per_w)
    c_d = np.tile(np.repeat(np.arange(1, 11, dtype=np.int64), c_per_w // 10), NUM_WAREHOUSES)
    c_id = np.tile(np.tile(np.arange(1, c_per_w // 10 + 1, dtype=np.int64), 10), NUM_WAREHOUSES)
    states = ["AL", "AK", "AZ", "CA", "NY", "TX", "WA", "FL", "IL", "MA"]
    c_state = [states[i % len(states)] for i in range(n_cust)]
    customers = pa.table({
        "c_id": pa.array(c_id),
        "c_d_id": pa.array(c_d),
        "c_w_id": pa.array(c_w),
        "c_last": pa.array([f"CUST_{i % 1000:04d}" for i in range(n_cust)]),
        "c_city": pa.array([f"City_{i % 50:02d}" for i in range(n_cust)]),
        "c_state": pa.array(c_state),
        "c_nationkey": pa.array(rng.integers(0, len(nations_list), size=n_cust, dtype=np.int64)),
        "c_balance": pa.array(np.round(rng.uniform(-500.0, 2500.0, size=n_cust), 2)),
    })

    # Stock: 10,000 items x 20 warehouses = 200,000 rows
    n_stock = NUM_WAREHOUSES * NUM_ITEMS
    s_w = np.repeat(w_ids, NUM_ITEMS)
    s_i = np.tile(i_ids, NUM_WAREHOUSES)
    stock = pa.table({
        "s_i_id": pa.array(s_i),
        "s_w_id": pa.array(s_w),
        "s_quantity": pa.array(rng.integers(10, 100, size=n_stock, dtype=np.int64)),
        "s_su_suppkey": pa.array(((s_i * s_w) % NUM_SUPPLIERS) + 1),
    })

    # Orders: 3,000 per warehouse = 60,000 rows
    n_ord = n_cust
    o_id = np.tile(np.tile(np.arange(1, c_per_w // 10 + 1, dtype=np.int64), 10), NUM_WAREHOUSES)
    o_years = rng.integers(2020, 2025, size=n_ord, dtype=np.int64)
    o_months = rng.integers(1, 13, size=n_ord, dtype=np.int64)
    o_days = rng.integers(1, 29, size=n_ord, dtype=np.int64)
    o_entry_d = o_years * 10000 + o_months * 100 + o_days
    orders = pa.table({
        "o_id": pa.array(o_id),
        "o_d_id": pa.array(c_d),
        "o_w_id": pa.array(c_w),
        "o_c_id": pa.array(c_id),
        "o_entry_d": pa.array(o_entry_d),
        "o_entry_year": pa.array(o_years),
        "o_carrier_id": pa.array(rng.integers(1, 11, size=n_ord, dtype=np.int64)),
        "o_ol_cnt": pa.array(np.full(n_ord, 10, dtype=np.int64)),
    })

    # Order_Line: 10 lines per order = 600,000 rows
    n_ol = n_ord * 10
    ol_o_id = np.repeat(o_id, 10)
    ol_d_id = np.repeat(c_d, 10)
    ol_w_id = np.repeat(c_w, 10)
    ol_num = np.tile(np.arange(1, 11, dtype=np.int64), n_ord)
    ol_i_id = rng.integers(1, NUM_ITEMS + 1, size=n_ol, dtype=np.int64)
    ol_supply_w = ol_w_id.copy()
    ol_deliv_d = np.repeat(o_entry_d, 10) + rng.integers(0, 15, size=n_ol, dtype=np.int64)
    ol_qty = rng.integers(1, 16, size=n_ol, dtype=np.int64)
    ol_amt = np.round(rng.uniform(10.0, 500.0, size=n_ol), 2)
    order_line = pa.table({
        "ol_o_id": pa.array(ol_o_id),
        "ol_d_id": pa.array(ol_d_id),
        "ol_w_id": pa.array(ol_w_id),
        "ol_number": pa.array(ol_num),
        "ol_i_id": pa.array(ol_i_id),
        "ol_supply_w_id": pa.array(ol_supply_w),
        "ol_delivery_d": pa.array(ol_deliv_d),
        "ol_quantity": pa.array(ol_qty),
        "ol_amount": pa.array(ol_amt),
    })

    tables = {
        "region": regions,
        "nation": nations,
        "supplier": suppliers,
        "item": items,
        "warehouse": warehouses,
        "customer": customers,
        "stock": stock,
        "orders": orders,
        "order_line": order_line,
    }
    return tables


def write_sqlite_db(tables):
    for ext in ("", "-wal", "-shm"):
        p = DB_PATH + ext
        if os.path.exists(p):
            os.remove(p)

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA temp_store=MEMORY;")

    ddls = [
        "CREATE TABLE region (r_regionkey INTEGER PRIMARY KEY, r_name TEXT);",
        "CREATE TABLE nation (n_nationkey INTEGER PRIMARY KEY, n_name TEXT, n_regionkey INTEGER);",
        "CREATE TABLE supplier (su_suppkey INTEGER PRIMARY KEY, su_name TEXT, su_nationkey INTEGER);",
        "CREATE TABLE item (i_id INTEGER PRIMARY KEY, i_name TEXT, i_price REAL, i_data TEXT);",
        "CREATE TABLE warehouse (w_id INTEGER PRIMARY KEY, w_ytd REAL);",
        "CREATE TABLE customer (c_id INTEGER, c_d_id INTEGER, c_w_id INTEGER, c_last TEXT, c_city TEXT, c_state TEXT, c_nationkey INTEGER, c_balance REAL, PRIMARY KEY (c_w_id, c_d_id, c_id));",
        "CREATE TABLE stock (s_i_id INTEGER, s_w_id INTEGER, s_quantity INTEGER, s_su_suppkey INTEGER, PRIMARY KEY (s_w_id, s_i_id));",
        "CREATE TABLE orders (o_id INTEGER, o_d_id INTEGER, o_w_id INTEGER, o_c_id INTEGER, o_entry_d INTEGER, o_entry_year INTEGER, o_carrier_id INTEGER, o_ol_cnt INTEGER, PRIMARY KEY (o_w_id, o_d_id, o_id));",
        "CREATE TABLE order_line (ol_o_id INTEGER, ol_d_id INTEGER, ol_w_id INTEGER, ol_number INTEGER, ol_i_id INTEGER, ol_supply_w_id INTEGER, ol_delivery_d INTEGER, ol_quantity INTEGER, ol_amount REAL, PRIMARY KEY (ol_w_id, ol_d_id, ol_o_id, ol_number));",
    ]
    for ddl in ddls:
        con.execute(ddl)

    for name, tbl in tables.items():
        cols = tbl.column_names
        placeholders = ",".join(["?"] * len(cols))
        sql = f"INSERT INTO {name} ({','.join(cols)}) VALUES ({placeholders})"
        py_cols = [tbl.column(c).to_pylist() for c in cols]
        rows = list(zip(*py_cols))
        con.executemany(sql, rows)
        con.commit()

    # Create standard OLTP/OLAP indexes on SQLite so baseline is realistic (indexed SQLite)
    con.execute("CREATE INDEX idx_ol_item ON order_line(ol_i_id);")
    con.execute("CREATE INDEX idx_ol_deliv ON order_line(ol_delivery_d);")
    con.execute("CREATE INDEX idx_ord_entry ON orders(o_entry_d);")
    con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    con.close()


def normalize_rows(rows):
    out = []
    for r in rows:
        nr = []
        for v in r:
            if isinstance(v, float):
                nr.append(round(v, 2))
            else:
                nr.append(v)
        out.append(tuple(nr))
    return out


def bench_olap_queries(tables):
    sq_con = sqlite3.connect(DB_PATH)
    sq_con.execute("PRAGMA cache_size=-65536;")

    df_ctx = datafusion.SessionContext()
    duck_con = duckdb.connect()
    for name, tbl in tables.items():
        df_ctx.register_record_batches(name, [tbl.to_batches()])
        duck_con.register(name, tbl)

    results = {}
    df_speedups = []
    duck_speedups = []

    print("\n=== CH-benCHmark 10-Query Analytical Suite (W=20, 600K order_line rows) ===")
    for qname, sql in CH_QUERIES.items():
        # SQLite WAL (indexed)
        t0 = time.perf_counter()
        sq_rows = sq_con.execute(sql).fetchall()
        sq_ms = (time.perf_counter() - t0) * 1000.0
        # Run 2nd time for warm cache median of 3 if fast (<2s)
        if sq_ms < 2000.0:
            times = [sq_ms]
            for _ in range(2):
                t0 = time.perf_counter()
                sq_rows = sq_con.execute(sql).fetchall()
                times.append((time.perf_counter() - t0) * 1000.0)
            sq_ms = statistics.median(times)

        # DataFusion via Substrait roundtrip
        df_plan = df_ctx.sql(sql)
        sub_bytes = df_substrait.Serde.serialize_bytes(sql, df_ctx)
        # Warmup
        deser = df_substrait.Serde.deserialize_bytes(sub_bytes)
        lp = df_substrait.Consumer.from_substrait_plan(df_ctx, deser)
        df_tbl = df_ctx.create_dataframe_from_logical_plan(lp).to_arrow_table()
        df_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            deser = df_substrait.Serde.deserialize_bytes(sub_bytes)
            lp = df_substrait.Consumer.from_substrait_plan(df_ctx, deser)
            df_tbl = df_ctx.create_dataframe_from_logical_plan(lp).to_arrow_table()
            df_times.append((time.perf_counter() - t0) * 1000.0)
        df_ms = statistics.median(df_times)
        df_rows = list(zip(*[df_tbl.column(c).to_pylist() for c in df_tbl.column_names])) if df_tbl.num_rows > 0 else []

        # DuckDB zero-copy Arrow
        duck_rows = duck_con.execute(sql).fetchall()
        duck_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            duck_rows = duck_con.execute(sql).fetchall()
            duck_times.append((time.perf_counter() - t0) * 1000.0)
        duck_ms = statistics.median(duck_times)

        # Verify exact parity
        sq_norm = normalize_rows(sq_rows)
        df_norm = normalize_rows(df_rows)
        dk_norm = normalize_rows(duck_rows)
        match_df = (len(sq_norm) == len(df_norm)) and all(
            all((abs(a - b) <= 0.05 if isinstance(a, float) and isinstance(b, float) else a == b)
                for a, b in zip(r1, r2))
            for r1, r2 in zip(sq_norm, df_norm)
        )
        match_dk = (len(sq_norm) == len(dk_norm)) and all(
            all((abs(a - b) <= 0.05 if isinstance(a, float) and isinstance(b, float) else a == b)
                for a, b in zip(r1, r2))
            for r1, r2 in zip(sq_norm, dk_norm)
        )
        assert match_df and match_dk, f"Mismatch on {qname}: sq={sq_norm[:2]} df={df_norm[:2]} dk={dk_norm[:2]}"

        sp_df = sq_ms / df_ms
        sp_dk = sq_ms / duck_ms
        df_speedups.append(sp_df)
        duck_speedups.append(sp_dk)
        print(f"  {qname:6s} | SQLite={sq_ms:8.1f}ms | Kairn-DF={df_ms:6.2f}ms ({sp_df:5.1f}x) | Kairn-DuckDB={duck_ms:6.2f}ms ({sp_dk:5.1f}x) | Match=OK")
        results[qname] = {
            "sqlite_ms": round(sq_ms, 2),
            "kairn_datafusion_ms": round(df_ms, 2),
            "kairn_duckdb_ms": round(duck_ms, 2),
            "speedup_datafusion": round(sp_df, 2),
            "speedup_duckdb": round(sp_dk, 2),
            "rows": len(sq_norm),
            "exact_match": True,
        }

    geo_df = math.exp(sum(math.log(x) for x in df_speedups) / len(df_speedups))
    geo_dk = math.exp(sum(math.log(x) for x in duck_speedups) / len(duck_speedups))
    print(f"  GEOMEAN | Kairn-DataFusion={geo_df:.2f}x | Kairn-DuckDB={geo_dk:.2f}x")
    sq_con.close()
    duck_con.close()
    return results, round(geo_df, 2), round(geo_dk, 2)


def run_concurrent_htap(mode: str, n_olap_streams: int, tables: dict):
    """
    Runs 1 TPC-C OLTP writer thread (New-Order + Payment + Order-Status mix) concurrently
    with n_olap_streams running CH-benCHmark analytical queries for DURATION_SEC.
    mode in {'sqlite_wal', 'kairn_datafusion', 'kairn_duckdb'}.
    """
    stop_evt = threading.Event()
    oltp_latencies_us = []
    olap_completed = [0]
    peak_wal_kb = [0.0]

    # Reset WAL cleanly before each run
    reset_con = sqlite3.connect(DB_PATH)
    reset_con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    reset_con.close()

    olap_cycle = [CH_QUERIES["CH-Q01"], CH_QUERIES["CH-Q06"], CH_QUERIES["CH-Q12"], CH_QUERIES["CH-Q14"]]

    def oltp_worker():
        con = sqlite3.connect(DB_PATH, timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        con.execute("PRAGMA wal_autocheckpoint=100;")
        rng = random.Random(42)
        next_oid = 100_000 + rng.randint(1, 50_000)
        ops = 0
        while not stop_evt.is_set():
            t0 = time.perf_counter()
            r = rng.random()
            w = rng.randint(1, NUM_WAREHOUSES)
            d = rng.randint(1, 10)
            c = rng.randint(1, 300)
            try:
                if r < 0.45:
                    # TPC-C New-Order (short write txn: 1 order + 3 order_lines + 1 stock update)
                    next_oid += 1
                    con.execute("BEGIN IMMEDIATE;")
                    con.execute(
                        "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, 20240601, 2024, 1, 3)",
                        (next_oid, d, w, c),
                    )
                    for ln in range(1, 4):
                        iid = rng.randint(1, NUM_ITEMS)
                        con.execute(
                            "INSERT OR REPLACE INTO order_line VALUES (?, ?, ?, ?, ?, ?, 20240602, 2, 45.50)",
                            (next_oid, d, w, ln, iid, w),
                        )
                    con.execute(
                        "UPDATE stock SET s_quantity = s_quantity - 1 WHERE s_w_id = ? AND s_i_id = ?",
                        (w, rng.randint(1, NUM_ITEMS)),
                    )
                    con.execute("COMMIT;")
                elif r < 0.88:
                    # TPC-C Payment (customer balance + warehouse YTD update)
                    con.execute("BEGIN IMMEDIATE;")
                    con.execute(
                        "UPDATE customer SET c_balance = c_balance - 25.0 WHERE c_w_id = ? AND c_d_id = ? AND c_id = ?",
                        (w, d, c),
                    )
                    con.execute("UPDATE warehouse SET w_ytd = w_ytd + 25.0 WHERE w_id = ?", (w,))
                    con.execute("COMMIT;")
                else:
                    # TPC-C Order-Status point lookup
                    con.execute(
                        "SELECT c_balance, c_last FROM customer WHERE c_w_id = ? AND c_d_id = ? AND c_id = ?",
                        (w, d, c),
                    ).fetchone()
                oltp_latencies_us.append((time.perf_counter() - t0) * 1e6)
                ops += 1
                if (ops & 63) == 0:
                    wal_file = DB_PATH + "-wal"
                    if os.path.exists(wal_file):
                        kb = os.path.getsize(wal_file) / 1024.0
                        if kb > peak_wal_kb[0]:
                            peak_wal_kb[0] = kb
            except sqlite3.OperationalError:
                try:
                    con.execute("ROLLBACK;")
                except Exception:
                    pass
        con.close()

    def olap_worker(worker_id):
        if mode == "sqlite_wal":
            con = sqlite3.connect(DB_PATH, timeout=30.0)
            idx = worker_id
            while not stop_evt.is_set():
                try:
                    con.execute(olap_cycle[idx % len(olap_cycle)]).fetchall()
                    olap_completed[0] += 1
                except Exception:
                    pass
                idx += 1
            con.close()
        elif mode == "kairn_datafusion":
            ctx = datafusion.SessionContext()
            for name, tbl in tables.items():
                ctx.register_record_batches(name, [tbl.to_batches()])
            plans = [df_substrait.Serde.serialize_bytes(q, ctx) for q in olap_cycle]
            idx = worker_id
            while not stop_evt.is_set():
                deser = df_substrait.Serde.deserialize_bytes(plans[idx % len(plans)])
                lp = df_substrait.Consumer.from_substrait_plan(ctx, deser)
                ctx.create_dataframe_from_logical_plan(lp).to_arrow_table()
                olap_completed[0] += 1
                idx += 1
        elif mode == "kairn_duckdb":
            con = duckdb.connect()
            for name, tbl in tables.items():
                con.register(name, tbl)
            idx = worker_id
            while not stop_evt.is_set():
                con.execute(olap_cycle[idx % len(olap_cycle)]).fetchall()
                olap_completed[0] += 1
                idx += 1
            con.close()

    threads = [threading.Thread(target=oltp_worker)]
    for wid in range(n_olap_streams):
        threads.append(threading.Thread(target=olap_worker, args=(wid,)))

    t_start = time.perf_counter()
    for t in threads:
        t.start()
    time.sleep(DURATION_SEC)
    stop_evt.set()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t_start

    wal_file = DB_PATH + "-wal"
    if os.path.exists(wal_file):
        kb = os.path.getsize(wal_file) / 1024.0
        if kb > peak_wal_kb[0]:
            peak_wal_kb[0] = kb

    oltp_latencies_us.sort()
    n_tx = len(oltp_latencies_us)
    tps = n_tx / elapsed
    p50 = oltp_latencies_us[int(n_tx * 0.50)] if n_tx else 0.0
    p99 = oltp_latencies_us[int(n_tx * 0.99)] if n_tx else 0.0
    qps = olap_completed[0] / elapsed
    return {
        "mode": mode,
        "olap_streams": n_olap_streams,
        "oltp_tps": round(tps, 1),
        "oltp_p50_us": round(p50, 1),
        "oltp_p99_us": round(p99, 1),
        "olap_qps": round(qps, 2),
        "peak_wal_kb": round(peak_wal_kb[0], 1),
    }


def main():
    print(f"Generating CH-benCHmark dataset (W={NUM_WAREHOUSES}, 600K order_line rows)...")
    t0 = time.perf_counter()
    tables = build_ch_dataset()
    write_sqlite_db(tables)
    db_mb = os.path.getsize(DB_PATH) / (1024.0 * 1024.0)
    print(f"SQLite CH-benCHmark DB ready: {db_mb:.1f} MB in {time.perf_counter() - t0:.1f}s")

    olap_results, geo_df, geo_dk = bench_olap_queries(tables)

    print("\n=== CH-benCHmark Concurrent HTAP Sweep (TPC-C OLTP + 0/2/4/8 OLAP Streams) ===")
    sweep = []
    for streams in [0, 2, 4, 8]:
        r_sq = run_concurrent_htap("sqlite_wal", streams, tables)
        r_df = run_concurrent_htap("kairn_datafusion", streams, tables)
        r_dk = run_concurrent_htap("kairn_duckdb", streams, tables)
        sweep.extend([r_sq, r_df, r_dk])
        print(
            f"  Streams={streams} | "
            f"SQLite: {r_sq['oltp_tps']:7.1f} TPS (p99={r_sq['oltp_p99_us']:7.1f}us, WAL={r_sq['peak_wal_kb']:7.1f}KB, OLAP={r_sq['olap_qps']:5.2f} q/s) | "
            f"Kairn-DF: {r_df['oltp_tps']:7.1f} TPS (p99={r_df['oltp_p99_us']:6.1f}us, WAL={r_df['peak_wal_kb']:6.1f}KB, OLAP={r_df['olap_qps']:5.1f} q/s) | "
            f"Kairn-Duck: {r_dk['oltp_tps']:7.1f} TPS (p99={r_dk['oltp_p99_us']:6.1f}us, WAL={r_dk['peak_wal_kb']:6.1f}KB, OLAP={r_dk['olap_qps']:5.1f} q/s)"
        )

    payload = {
        "hardware": "Apple M1 Pro (16GB UMA, macOS arm64)",
        "warehouses": NUM_WAREHOUSES,
        "order_line_rows": 600_000,
        "sqlite_db_mb": round(db_mb, 2),
        "olap_queries": olap_results,
        "olap_geomean_speedup_datafusion": geo_df,
        "olap_geomean_speedup_duckdb": geo_dk,
        "htap_sweep": sweep,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved CH-benCHmark results to {OUT_JSON}")

    for ext in ("", "-wal", "-shm"):
        p = DB_PATH + ext
        if os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    main()
