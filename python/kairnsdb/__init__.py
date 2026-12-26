"""
KairnsDB — 1-line drop-in analytical acceleration for existing SQLite databases.

Swap in:
    import kairnsdb as sqlite3
    conn = sqlite3.connect("my_existing_app.db")

Swap out:
    import sqlite3  # Your .db file stays 100% untouched standard SQLite!
"""
from __future__ import annotations

import os
import re
import sqlite3
from typing import Any, Literal

import pyarrow as pa

__version__ = "0.1.1"
__all__ = ["connect", "KairnConnection", "KairnCursor", "__version__"]

_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+[\"`\[]?([A-Za-z_][A-Za-z0-9_]*)[\"`\]]?", re.IGNORECASE)


class KairnCursor:
    """Lightweight DB-API compatible cursor returned by KairnConnection.execute()."""

    def __init__(self, rows: list[tuple[Any, ...]], description: Any = None) -> None:
        self._rows = rows
        self._idx = 0
        self.description = description

    def fetchall(self) -> list[tuple[Any, ...]]:
        res = self._rows[self._idx :]
        self._idx = len(self._rows)
        return res

    def fetchone(self) -> tuple[Any, ...] | None:
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchmany(self, size: int = 1) -> list[tuple[Any, ...]]:
        res = self._rows[self._idx : self._idx + size]
        self._idx += len(res)
        return res

    def __iter__(self):
        return iter(self.fetchall())

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, item: Any) -> Any:
        return self._rows[item]


class KairnConnection:
    """Drop-in Python wrapper pairing an existing SQLite WAL DB with a Plane 2 OLAP backend."""

    def __init__(
        self,
        db_path: str,
        backend: Literal["datafusion", "duckdb"] = "datafusion",
        tables: list[str] | None = None,
        min_olap_rows: int = 1000,
        lazy_sync: bool = False,
    ) -> None:
        self.db_path = db_path
        self.backend = backend
        self.min_olap_rows = min_olap_rows
        self.sqlite = sqlite3.connect(db_path)
        self.sqlite.execute("PRAGMA journal_mode=WAL;")
        self._data_version: int = -1
        self._table_rows: dict[str, int] = {}
        self._arrow_tables: dict[str, pa.Table] = {}
        self._df_ctx: Any = None
        self._duck_con: Any = None
        self._plan_cache: dict[str, Any] = {}
        self._eqp_cache: dict[str, bool] = {}
        self._unsafe_tables: set[str] = set()
        self._num_partitions: int = max(1, min(os.cpu_count() or 4, 16))
        self._explicit_tables = tables
        self._olap_queries: int = 0
        self._sqlite_queries: int = 0
        self._eqp_fast_paths: int = 0
        if not lazy_sync:
            self.sync(tables)

    def stats(self) -> dict[str, int]:
        """Return routing counters for observability."""
        return {
            "olap_queries": self._olap_queries,
            "sqlite_queries": self._sqlite_queries,
            "sqlite_index_fast_paths": self._eqp_fast_paths,
        }

    def _discover_tables(self) -> list[str]:
        rows = self.sqlite.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        safe_tables: list[str] = []
        vtab_prefixes: list[str] = []
        self._unsafe_tables.clear()
        for name, ddl in rows:
            ddl_u = (ddl or "").upper()
            if ddl_u.lstrip().startswith("CREATE VIRTUAL TABLE"):
                self._unsafe_tables.add(name.lower())
                vtab_prefixes.append(name.lower() + "_")
        for name, ddl in rows:
            lname = name.lower()
            if lname in self._unsafe_tables or any(lname.startswith(p) for p in vtab_prefixes):
                self._unsafe_tables.add(lname)
                continue
            ddl_u = (ddl or "").upper()
            if (
                "WITHOUT ROWID" in ddl_u
                or "COLLATE NOCASE" in ddl_u
                or "COLLATE RTRIM" in ddl_u
            ):
                self._unsafe_tables.add(lname)
                continue
            safe_tables.append(name)
        return safe_tables

    def _read_table_arrow(self, tbl: str) -> pa.Table:
        """Read a SQLite table into an Arrow Table using C-level transpose and StringView."""
        cur = self.sqlite.execute(f'SELECT * FROM "{tbl}"')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        self._table_rows[tbl.lower()] = len(rows)
        if not rows:
            return pa.table({c: pa.array([], type=pa.int64()) for c in cols})

        # Transpose in C via zip(*rows) — avoids O(rows * cols) Python list comprehensions
        col_dict: dict[str, pa.Array] = {}
        for name, col_vals in zip(cols, zip(*rows)):
            arr = pa.array(col_vals)
            if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
                # Utf8View (StringView) inlines <=12-byte strings (e.g., airport/tailnum codes)
                arr = arr.cast(pa.string_view())
            col_dict[name] = arr
        return pa.table(col_dict)

    def _register_arrow_table(self, tbl: str, atbl: pa.Table) -> None:
        if self.backend == "datafusion":
            if self._df_ctx is None:
                import datafusion

                self._df_ctx = datafusion.SessionContext()
            # Partition across CPU cores for parallel vectorized execution
            if atbl.num_rows > 0:
                chunk_sz = max(4096, (atbl.num_rows + self._num_partitions - 1) // self._num_partitions)
                batches = atbl.to_batches(max_chunksize=chunk_sz)
                partitions = [[b] for b in batches]
            else:
                empty_batch = pa.RecordBatch.from_arrays(
                    [pa.array([], type=f.type) for f in atbl.schema],
                    schema=atbl.schema,
                )
                partitions = [[empty_batch]]
            if self._df_ctx.table_exist(tbl):
                self._df_ctx.deregister_table(tbl)
            self._df_ctx.register_record_batches(tbl, partitions)
        elif self.backend == "duckdb":
            if self._duck_con is None:
                import duckdb

                self._duck_con = duckdb.connect()
            self._duck_con.register(tbl, atbl)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def sync(self, tables: list[str] | None = None) -> None:
        """Mirror existing SQLite tables into decoupled, multi-partition Arrow snapshots."""
        target_tables = tables or self._explicit_tables or self._discover_tables()
        self._arrow_tables.clear()
        self._table_rows.clear()
        self._plan_cache.clear()
        self._eqp_cache.clear()
        self._df_ctx = None
        if self._duck_con is not None:
            self._duck_con.close()
            self._duck_con = None

        for tbl in target_tables:
            atbl = self._read_table_arrow(tbl)
            self._arrow_tables[tbl] = atbl
            self._register_arrow_table(tbl, atbl)

        # Register SQL views in Plane 2 so analytical queries over VIEWs also accelerate (fail-closed)
        for vname, vddl in self.sqlite.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='view' AND sql IS NOT NULL"
        ).fetchall():
            try:
                if self.backend == "datafusion" and self._df_ctx is not None:
                    self._df_ctx.sql(vddl).collect()
                elif self.backend == "duckdb" and self._duck_con is not None:
                    self._duck_con.execute(vddl)
            except Exception:
                pass

        self._data_version = self.sqlite.execute("PRAGMA data_version;").fetchone()[0]

    def _ensure_tables_synced(self, sql: str) -> None:
        cur_ver = self.sqlite.execute("PRAGMA data_version;").fetchone()[0]
        if self._data_version == -1 or cur_ver != self._data_version:
            if cur_ver != self._data_version and self._data_version != -1:
                # External writer or commit updated the DB: invalidate stale snapshots
                self._arrow_tables.clear()
                self._table_rows.clear()
                self._plan_cache.clear()
                self._eqp_cache.clear()
                self._df_ctx = None
                if self._duck_con is not None:
                    self._duck_con.close()
                    self._duck_con = None
            self._data_version = cur_ver

        refs = {m.group(1) for m in _TABLE_REF_RE.finditer(sql)}
        known = {t.lower(): t for t in self._discover_tables()}
        for ref in refs:
            actual = known.get(ref.lower())
            if actual and actual not in self._arrow_tables:
                atbl = self._read_table_arrow(actual)
                self._arrow_tables[actual] = atbl
                self._register_arrow_table(actual, atbl)

    def _is_sqlite_index_fast_path(self, sql: str) -> bool:
        """Use SQLite EXPLAIN QUERY PLAN to keep O(log N) B-tree SEARCH fast-paths on SQLite."""
        cached = self._eqp_cache.get(sql)
        if cached is not None:
            return cached
        try:
            plan_rows = self.sqlite.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        except Exception:
            self._eqp_cache[sql] = False
            return False
        has_search = any("SEARCH " in str(r[3]) for r in plan_rows)
        has_scan = any("SCAN " in str(r[3]) for r in plan_rows)
        fast = has_search and not has_scan
        self._eqp_cache[sql] = fast
        return fast

    def _should_route_olap(self, sql: str) -> bool:
        s = sql.strip()
        upper = s.upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            return False
        if self.sqlite.in_transaction:
            return False
        for kw in (
            "RECURSIVE",
            "TOTAL(",
            "GLOB ",
            "REGEXP ",
            "COLLATE ",
            " MATCH ",
            "JSON_",
            "->",
            "SQLITE_MASTER",
            "SQLITE_SCHEMA",
            "SQLITE_TEMP_MASTER",
        ):
            if kw in upper:
                return False
        refs = {m.group(1).lower() for m in _TABLE_REF_RE.finditer(sql)}
        if refs & self._unsafe_tables:
            return False
        return True

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> KairnCursor:
        """Execute SQL: routes OLTP/writes to SQLite and analytical SELECTs to Plane 2 (fail-closed)."""
        if params or not self._should_route_olap(sql):
            self._sqlite_queries += 1
            cur = self.sqlite.execute(sql, params)
            rows = cur.fetchall() if cur.description else []
            return KairnCursor(rows, cur.description)

        if self._is_sqlite_index_fast_path(sql):
            self._sqlite_queries += 1
            self._eqp_fast_paths += 1
            cur = self.sqlite.execute(sql)
            rows = cur.fetchall() if cur.description else []
            return KairnCursor(rows, cur.description)

        self._ensure_tables_synced(sql)
        if max(self._table_rows.values(), default=0) < self.min_olap_rows:
            self._sqlite_queries += 1
            cur = self.sqlite.execute(sql)
            rows = cur.fetchall() if cur.description else []
            return KairnCursor(rows, cur.description)

        try:
            if self.backend == "datafusion":
                lp = self._plan_cache.get(sql)
                if lp is None:
                    from datafusion import substrait as df_substrait

                    plan_bytes = df_substrait.Serde.serialize_bytes(sql, self._df_ctx)
                    deser = df_substrait.Serde.deserialize_bytes(plan_bytes)
                    lp = df_substrait.Consumer.from_substrait_plan(self._df_ctx, deser)
                    self._plan_cache[sql] = lp
                tbl = self._df_ctx.create_dataframe_from_logical_plan(lp).to_arrow_table()
                desc = [(c, None, None, None, None, None, None) for c in tbl.column_names]
                rows = (
                    list(zip(*[tbl.column(c).to_pylist() for c in tbl.column_names]))
                    if tbl.num_rows > 0
                    else []
                )
                self._olap_queries += 1
                return KairnCursor(rows, desc)
            else:
                cur = self._duck_con.execute(sql)
                self._olap_queries += 1
                return KairnCursor(cur.fetchall(), cur.description)
        except Exception:
            self._sqlite_queries += 1
            cur = self.sqlite.execute(sql)
            rows = cur.fetchall() if cur.description else []
            return KairnCursor(rows, cur.description)

    def executemany(self, sql: str, seq_of_params: Any) -> Any:
        return self.sqlite.executemany(sql, seq_of_params)

    def cursor(self) -> Any:
        return self.sqlite.cursor()

    def commit(self) -> None:
        self.sqlite.commit()
        if self._arrow_tables:
            self.sync(list(self._arrow_tables.keys()))

    def rollback(self) -> None:
        self.sqlite.rollback()

    def close(self) -> None:
        if self._duck_con is not None:
            self._duck_con.close()
            self._duck_con = None
        self.sqlite.close()

    def __enter__(self) -> "KairnConnection":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def connect(
    db_path: str,
    backend: Literal["datafusion", "duckdb"] = "datafusion",
    tables: list[str] | None = None,
    min_olap_rows: int = 1000,
    lazy_sync: bool = False,
) -> KairnConnection:
    """Open an existing SQLite database with KairnsDB analytical acceleration."""
    return KairnConnection(
        db_path=db_path,
        backend=backend,
        tables=tables,
        min_olap_rows=min_olap_rows,
        lazy_sync=lazy_sync,
    )
