#!/usr/bin/env python3
"""Replay downstream queries through the public KairnsDB Python API.

From the repo root, with the DuckDB extra and NumPy installed:
  PYTHONPATH=python python bench/bench_downstream_workloads.py \
    --nsys bench/engine-bakeoff/data_nsys_synth/llm_train_trace.sqlite \
    --datasette /path/to/global-power-plants.db --output /path/to/results.json

Pass --dogsheep for a hacker-news-to-sqlite export. The default Recorder database
is a generated fixture for the hourly statistics tables. Supply --recorder and
--recorder-start for an existing database.
All engines open temporary database copies. The source files are read only.
"""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import shutil
import sqlite3
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter

import kairnsdb
from bench_nsys_trace import NSYS_QUERIES


RECORDER_START = 1735689600  # 2025-01-01 UTC
POWER_PLANTS = "global-power-plants"
ENGINES = ("sqlite", "datafusion", "duckdb")


def recorder_fixture(path):
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE statistics_meta (
                id INTEGER PRIMARY KEY, statistic_id VARCHAR(255),
                source VARCHAR(32), unit_of_measurement VARCHAR(255),
                has_mean BOOLEAN, has_sum BOOLEAN, name VARCHAR(255)
            );
            CREATE UNIQUE INDEX ix_statistics_meta_statistic_id
                ON statistics_meta(statistic_id);
            CREATE TABLE statistics (
                id INTEGER PRIMARY KEY, metadata_id INTEGER REFERENCES statistics_meta(id),
                start_ts FLOAT, created_ts FLOAT, mean FLOAT, min FLOAT, max FLOAT,
                last_reset_ts FLOAT, state FLOAT, sum FLOAT
            );
            CREATE INDEX ix_statistics_start_ts ON statistics(start_ts);
            CREATE UNIQUE INDEX ix_statistics_statistic_id_start_ts
                ON statistics(metadata_id, start_ts);
        """)
        conn.executemany(
            "INSERT INTO statistics_meta (id, statistic_id, source, unit_of_measurement, has_sum) "
            "VALUES (?, ?, 'recorder', 'kWh', 1)",
            ((sensor, f"sensor.energy_{sensor:03d}") for sensor in range(1, 129)),
        )
        conn.execute("""
            WITH RECURSIVE hours(hour) AS (
                VALUES (0) UNION ALL SELECT hour + 1 FROM hours WHERE hour < 8759
            )
            INSERT INTO statistics (metadata_id, start_ts, created_ts, state, sum)
            SELECT m.id, ? + hour * 3600, ? + (hour + 1) * 3600,
                   hour * (1 + m.id % 16) * 0.125, hour * (1 + m.id % 16) * 0.125
            FROM hours CROSS JOIN statistics_meta m
        """, (RECORDER_START, RECORDER_START))
        conn.execute("ANALYZE")
        conn.commit()


def recorder_queries(start):
    fleet = """
        SELECT m.statistic_id, COUNT(*) AS samples,
               MAX(s.sum) - MIN(s.sum) AS observed_delta
        FROM statistics s JOIN statistics_meta m ON m.id = s.metadata_id
        WHERE s.start_ts >= {start} AND s.start_ts < {stop}
          AND m.unit_of_measurement = 'kWh'
        GROUP BY m.statistic_id ORDER BY m.statistic_id
    """
    # The fixture has monotonic cumulative readings. This measures the delta
    # between the first and last samples, rather than calendar-boundary usage.
    stop = start + 30 * 86400
    return {
        "30_day_energy_by_sensor": (fleet.format(start=start, stop=stop), ()),
        "30_day_energy_by_sensor_bound": (fleet.format(start="?", stop="?"), (start, stop)),
    }


def timed(call):
    start = perf_counter()
    result = call()
    return result, (perf_counter() - start) * 1000


def same_value(expected, actual):
    if type(expected) is float and type(actual) is float:
        return math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-8)
    return expected == actual


def compare(expected, actual):
    if expected == actual:
        return "exact"
    if len(expected) == len(actual) and all(
        len(left) == len(right) and all(map(same_value, left, right))
        for left, right in zip(expected, actual)
    ):
        return "float_tolerance"
    return "mismatch"


def connect(path, engine, scoped_tables):
    if engine == "sqlite":
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn
    return kairnsdb.connect(str(path), backend=engine, tables=scoped_tables)


def route(conn, engine, sql, params):
    if engine == "sqlite":
        return "sqlite"
    statements = []
    conn.sqlite.set_trace_callback(statements.append)
    try:
        conn.execute(sql, params).fetchall()
    finally:
        conn.sqlite.set_trace_callback(None)
    original = " ".join(sql.upper().split()).split("?")[0].rstrip()
    return "sqlite_fallback" if any(
        " ".join(statement.upper().split()).startswith(original)
        for statement in statements
    ) else engine


def benchmark(source, queries, counted_tables, repeat, scratch, scoped_tables=None):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
        if original.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"SQLite quick_check failed for {source}")
        counts = {
            table: original.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            for table in counted_tables
        }
        index_names = [
            row[0] for row in original.execute(
                "SELECT name FROM sqlite_master WHERE type='index' ORDER BY name"
            )
        ]
        baseline_path = scratch / "snapshot.sqlite"
        with closing(sqlite3.connect(baseline_path)) as snapshot:
            original.backup(snapshot)

    result = {
        "source_file": source.name,
        "source_bytes": source.stat().st_size,
        "snapshot_sha256": sha256(baseline_path.read_bytes()).hexdigest(),
        "table_rows": counts,
        "sqlite_indexes": index_names,
        "mirrored_table_scope": scoped_tables or "all",
        "startup_ms": {},
        "startup_errors": {},
        "queries": {},
    }
    with ExitStack() as stack:
        connections = {}
        for engine in ENGINES:
            path = scratch / f"{engine}.sqlite"
            shutil.copyfile(baseline_path, path)
            print(f"Opening {source.name} with {engine}", flush=True)
            try:
                conn, ms = timed(lambda: connect(path, engine, scoped_tables))
            except Exception as error:
                if engine == "sqlite":
                    raise
                result["startup_errors"][engine] = f"{type(error).__name__}: {error}"
                print(result["startup_errors"][engine], flush=True)
                continue
            connections[engine] = stack.enter_context(closing(conn))
            result["startup_ms"][engine] = ms

        available = tuple(connections)
        for name, (sql, params) in queries.items():
            print(f"Running {name}", flush=True)
            first = {}
            for engine, conn in connections.items():
                first[engine] = timed(lambda: conn.execute(sql, params).fetchall())
            expected = first["sqlite"][0]
            samples = {engine: [] for engine in available}
            parity = {engine: {compare(expected, first[engine][0])} for engine in available}
            for trial in range(repeat):
                offset = trial % len(available)
                for engine in available[offset:] + available[:offset]:
                    rows, ms = timed(lambda: connections[engine].execute(sql, params).fetchall())
                    samples[engine].append(ms)
                    parity[engine].add(compare(expected, rows))
            result["queries"][name] = {
                "sql": sql.strip(),
                "params": params,
                "result_rows": len(expected),
                "sqlite_result_sha256": sha256(json.dumps(expected).encode()).hexdigest(),
                "engines": {
                    engine: {
                        "route": route(connections[engine], engine, sql, params),
                        "parity": sorted(parity[engine]),
                        "first_ms": first[engine][1],
                        "median_ms": statistics.median(samples[engine]),
                        "p95_ms": sorted(samples[engine])[math.ceil(0.95 * repeat) - 1],
                        "samples_ms": samples[engine],
                    }
                    for engine in available
                },
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsys", type=Path)
    parser.add_argument("--nsys-quote-identifiers", action="store_true",
                        help="Also replay the kernel summary with its mixed-case column quoted.")
    parser.add_argument("--datasette", type=Path)
    parser.add_argument("--dogsheep", type=Path)
    parser.add_argument("--dogsheep-items-only", action="store_true",
                        help="Also replay the Dogsheep query while mirroring only its items table.")
    parser.add_argument("--recorder", type=Path)
    parser.add_argument("--recorder-start", type=int, default=RECORDER_START)
    parser.add_argument("--skip-recorder", action="store_true")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "kairnsdb": kairnsdb.__version__,
        "dependencies": {pkg: version(pkg) for pkg in ("datafusion", "duckdb", "pyarrow")},
        "timed_repeats": args.repeat,
        "fixtures": {},
    }
    with TemporaryDirectory(prefix="kairns-downstream-") as directory:
        root = Path(directory)
        workloads = {}
        if args.nsys:
            kernel_summary = NSYS_QUERIES["cuda_gpu_kern_sum"]
            nsys_queries = {"cuda_gpu_kern_sum": (kernel_summary, ())}
            if args.nsys_quote_identifiers:
                quoted = kernel_summary.replace('k.demangledName', 'k."demangledName"')
                nsys_queries["cuda_gpu_kern_sum_quoted"] = (quoted, ())
            workloads["nsys"] = (
                args.nsys, nsys_queries, ("CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"),
            )
        if args.datasette:
            workloads["datasette"] = (args.datasette, {
                "capacity_by_fuel": (f"""
                    SELECT primary_fuel, COUNT(*) AS plants, SUM(capacity_mw) AS capacity_mw
                    FROM "{POWER_PLANTS}" GROUP BY primary_fuel ORDER BY primary_fuel
                """, ()),
                "indexed_country_facet": (f"""
                    SELECT primary_fuel, COUNT(*) AS plants
                    FROM "{POWER_PLANTS}" WHERE country_long = 'United States of America'
                    GROUP BY primary_fuel ORDER BY primary_fuel
                """, ()),
            }, (POWER_PLANTS,))
        if args.dogsheep:
            workloads["dogsheep"] = (args.dogsheep, {
                "comment_activity_by_author": ("""
                    SELECT "by", COUNT(*) AS comments, COUNT(DISTINCT parent) AS parents
                    FROM items WHERE "type" = 'comment' AND "by" IS NOT NULL
                    GROUP BY "by" ORDER BY comments DESC, "by"
                """, ()),
            }, ("items",))
            if args.dogsheep_items_only:
                workloads["dogsheep_items_only"] = workloads["dogsheep"]
        if not args.skip_recorder:
            recorder = args.recorder or root / "synthetic-recorder.sqlite"
            if args.recorder is None:
                recorder_fixture(recorder)
            workloads["recorder"] = (
                recorder, recorder_queries(args.recorder_start), ("statistics", "statistics_meta"),
            )

        for name, (source, queries, tables) in workloads.items():
            scratch = root / name
            scratch.mkdir()
            scoped_tables = list(tables) if name == "dogsheep_items_only" else None
            result["fixtures"][name] = benchmark(
                source, queries, tables, args.repeat, scratch, scoped_tables
            )
            args.output.write_text(json.dumps(result, indent=2) + "\n")

    if any(
        "mismatch" in metrics["parity"]
        for fixture in result["fixtures"].values()
        for query in fixture["queries"].values()
        for metrics in query["engines"].values()
    ):
        raise SystemExit("At least one result differed from SQLite. See the JSON evidence.")


if __name__ == "__main__":
    main()
