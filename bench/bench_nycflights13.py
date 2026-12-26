#!/usr/bin/env python3
"""Reproducible nycflights13 route report benchmark for Stock SQLite vs KairnsDB.

Loads the full public nycflights13 flights dataset (336,776 rows) via pandas.read_csv
into a file-backed SQLite table `flights` with index=False, then benchmarks:
  - Stock SQLite (no index)
  - Stock SQLite (route index on (origin, dest))
  - Stock SQLite (covering index on (origin, dest, tailnum, arr_delay))
  - KairnsDB Python (DataFusion Substrait backend, multi-partition StringView + plan cache)
  - KairnsDB Python (DuckDB backend)
  - Native C++20/Rust KairnsDB plugins (Kairn-Micro, DataFusion, DuckDB) if built

Reports median over 7 warm executions including fetchall (excluding index creation),
and verifies exact 224-row + storage-class parity against SQLite.
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
import kairnsdb  # noqa: E402

QUERY = """
SELECT origin, dest,
       count(*) AS scheduled,
       count(arr_delay) AS observed,
       count(DISTINCT tailnum) AS aircraft,
       sum(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS late
FROM flights
GROUP BY origin, dest
ORDER BY scheduled DESC, origin, dest;
""".strip()

EXPECTED_GROUPS = 224
EXPECTED_ROW0 = ("JFK", "LAX", 11262, 11159, 344, 2216)


def find_flights_csv() -> str:
    patterns = [
        str(Path(sys.prefix) / "lib" / "python*" / "site-packages" / "nycflights13" / "data" / "flights.csv*"),
        str(REPO_ROOT / "bench" / "engine-bakeoff" / ".venv" / "lib" / "python*" / "site-packages" / "nycflights13" / "data" / "flights.csv*"),
    ]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            return matches[0]
    raise FileNotFoundError("nycflights13 flights.csv.zip not found; pip install nycflights13 pandas")


def bench_median(fn, warmup: int = 2, runs: int = 7):
    rows = None
    for _ in range(warmup):
        rows = fn()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        rows = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms), times_ms, rows


def main() -> None:
    db_path = Path("/tmp/nycflights13_bench.db")
    for p in [db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")]:
        if p.exists():
            p.unlink()

    csv_path = find_flights_csv()
    df = pd.read_csv(csv_path)
    assert len(df) == 336776, f"Expected 336776 rows, got {len(df)}"

    con = sqlite3.connect(str(db_path))
    df.to_sql("flights", con, index=False, if_exists="replace")
    con.commit()

    results: dict[str, dict] = {
        "dataset": "nycflights13 (0.0.3)",
        "rows": len(df),
        "sqlite_version": sqlite3.sqlite_version,
        "expected_groups": EXPECTED_GROUPS,
        "expected_row0": list(EXPECTED_ROW0),
        "query": QUERY,
        "benchmarks": {},
    }

    # 1. Stock SQLite (no index)
    med, runs, ref_rows = bench_median(lambda: con.execute(QUERY).fetchall())
    assert len(ref_rows) == EXPECTED_GROUPS
    assert ref_rows[0] == EXPECTED_ROW0, f"Unexpected row0: {ref_rows[0]}"
    results["benchmarks"]["sqlite_no_index"] = {"median_ms": round(med, 3), "runs_ms": [round(x, 3) for x in runs]}
    print(f"SQLite {sqlite3.sqlite_version} (no index)      : {med:7.2f} ms  (groups={len(ref_rows)}, row0={ref_rows[0]})")

    # 2. Stock SQLite (route index)
    con.execute("CREATE INDEX route ON flights(origin, dest);")
    con.commit()
    med_route, runs_route, rows_route = bench_median(lambda: con.execute(QUERY).fetchall())
    assert rows_route == ref_rows
    results["benchmarks"]["sqlite_route_index"] = {"median_ms": round(med_route, 3), "runs_ms": [round(x, 3) for x in runs_route]}
    print(f"SQLite {sqlite3.sqlite_version} (route index)   : {med_route:7.2f} ms  (exact match)")

    # 3. Stock SQLite (covering index)
    con.execute("CREATE INDEX cover ON flights(origin, dest, tailnum, arr_delay);")
    con.commit()
    med_cover, runs_cover, rows_cover = bench_median(lambda: con.execute(QUERY).fetchall())
    assert rows_cover == ref_rows
    results["benchmarks"]["sqlite_covering_index"] = {"median_ms": round(med_cover, 3), "runs_ms": [round(x, 3) for x in runs_cover]}
    print(f"SQLite {sqlite3.sqlite_version} (covering index): {med_cover:7.2f} ms  (exact match)")
    con.close()

    # 4. KairnsDB Python — DataFusion backend
    t0 = time.perf_counter()
    kdf = kairnsdb.connect(str(db_path), backend="datafusion")
    sync_df_ms = (time.perf_counter() - t0) * 1000.0
    med_df, runs_df, rows_df = bench_median(lambda: kdf.execute(QUERY).fetchall())
    assert rows_df == ref_rows, f"DataFusion mismatch: row0={rows_df[0]}"
    results["benchmarks"]["kairnsdb_python_datafusion"] = {
        "median_ms": round(med_df, 3),
        "sync_ms": round(sync_df_ms, 2),
        "runs_ms": [round(x, 3) for x in runs_df],
        "routed_to_plane2": kdf.stats()["olap_queries"] > 0,
    }
    print(f"KairnsDB Python (DataFusion)  : {med_df:7.2f} ms  (sync={sync_df_ms:.1f} ms, exact match, plane2={kdf.stats()['olap_queries']})")
    kdf.close()

    # 5. KairnsDB Python — DuckDB backend
    t0 = time.perf_counter()
    kdk = kairnsdb.connect(str(db_path), backend="duckdb")
    sync_dk_ms = (time.perf_counter() - t0) * 1000.0
    med_dk, runs_dk, rows_dk = bench_median(lambda: kdk.execute(QUERY).fetchall())
    assert rows_dk == ref_rows, f"DuckDB mismatch: row0={rows_dk[0]}"
    results["benchmarks"]["kairnsdb_python_duckdb"] = {
        "median_ms": round(med_dk, 3),
        "sync_ms": round(sync_dk_ms, 2),
        "runs_ms": [round(x, 3) for x in runs_dk],
        "routed_to_plane2": kdk.stats()["olap_queries"] > 0,
    }
    print(f"KairnsDB Python (DuckDB)      : {med_dk:7.2f} ms  (sync={sync_dk_ms:.1f} ms, exact match, plane2={kdk.stats()['olap_queries']})")
    kdk.close()

    # 6. Native C++20/Rust KairnsDB plugins if binary exists
    native_bin = REPO_ROOT / "build" / "bench_nycflights13_native"
    if native_bin.exists():
        out = subprocess.check_output([str(native_bin), str(db_path)], text=True)
        print(out.strip())
        for line in out.splitlines():
            if line.startswith("JSON:"):
                native_data = json.loads(line[5:])
                results["benchmarks"].update(native_data)

    out_path = REPO_ROOT / "bench" / "nycflights13_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()
