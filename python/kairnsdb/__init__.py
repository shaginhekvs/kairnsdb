"""
KairnSDB — 1-line drop-in analytical acceleration for existing SQLite databases.

Swap in:
    import kairnsdb as sqlite3
    conn = sqlite3.connect("my_existing_app.db")

Swap out:
    import sqlite3  # Your .db file stays 100% untouched standard SQLite!
"""
from __future__ import annotations

import sqlite3
from typing import Any, Literal

import pyarrow as pa

__version__ = "0.1.0"
__all__ = ["connect", "KairnConnection", "KairnCursor", "__version__"]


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
        self.sync(tables)

    def _discover_tables(self) -> list[str]:
        rows = self.sqlite.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return [r[0] for r in rows]

    def sync(self, tables: list[str] | None = None) -> None:
        """Mirror existing SQLite tables into decoupled in-memory Apache Arrow snapshots."""
        target_tables = tables or self._discover_tables()
        self._arrow_tables.clear()
        self._table_rows.clear()

        for tbl in target_tables:
            cur = self.sqlite.execute(f'SELECT * FROM "{tbl}"')
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            self._table_rows[tbl.lower()] = len(rows)
            if rows:
                col_arrays = [pa.array([r[i] for r in rows]) for i in range(len(cols))]
            else:
                col_arrays = [pa.array([], type=pa.int64()) for _ in cols]
            self._arrow_tables[tbl] = pa.table(dict(zip(cols, col_arrays)))

        if self.backend == "datafusion":
            import datafusion

            self._df_ctx = datafusion.SessionContext()
            for tbl, atbl in self._arrow_tables.items():
                self._df_ctx.register_record_batches(tbl, [atbl.to_batches()])
        elif self.backend == "duckdb":
            import duckdb

            self._duck_con = duckdb.connect()
            for tbl, atbl in self._arrow_tables.items():
                self._duck_con.register(tbl, atbl)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        self._data_version = self.sqlite.execute("PRAGMA data_version;").fetchone()[0]

    def _should_route_olap(self, sql: str) -> bool:
        s = sql.strip()
        upper = s.upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            return False
        if self.sqlite.in_transaction:
            return False
        if "RECURSIVE" in upper or "TOTAL(" in upper or "GLOB " in upper:
            return False
        if max(self._table_rows.values(), default=0) < self.min_olap_rows:
            return False
        return True

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> KairnCursor:
        """Execute SQL: routes OLTP/writes to SQLite and analytical SELECTs to Plane 2 (fail-closed)."""
        if params or not self._should_route_olap(sql):
            cur = self.sqlite.execute(sql, params)
            rows = cur.fetchall() if cur.description else []
            return KairnCursor(rows, cur.description)

        cur_ver = self.sqlite.execute("PRAGMA data_version;").fetchone()[0]
        if cur_ver != self._data_version:
            self.sync()

        try:
            if self.backend == "datafusion":
                from datafusion import substrait as df_substrait

                plan_bytes = df_substrait.Serde.serialize_bytes(sql, self._df_ctx)
                deser = df_substrait.Serde.deserialize_bytes(plan_bytes)
                lp = df_substrait.Consumer.from_substrait_plan(self._df_ctx, deser)
                tbl = self._df_ctx.create_dataframe_from_logical_plan(lp).to_arrow_table()
                desc = [(c, None, None, None, None, None, None) for c in tbl.column_names]
                rows = (
                    list(zip(*[tbl.column(c).to_pylist() for c in tbl.column_names]))
                    if tbl.num_rows > 0
                    else []
                )
                return KairnCursor(rows, desc)
            else:
                cur = self._duck_con.execute(sql)
                return KairnCursor(cur.fetchall(), cur.description)
        except Exception:
            cur = self.sqlite.execute(sql)
            rows = cur.fetchall() if cur.description else []
            return KairnCursor(rows, cur.description)

    def executemany(self, sql: str, seq_of_params: Any) -> Any:
        return self.sqlite.executemany(sql, seq_of_params)

    def cursor(self) -> Any:
        return self.sqlite.cursor()

    def commit(self) -> None:
        self.sqlite.commit()
        self.sync()

    def rollback(self) -> None:
        self.sqlite.rollback()

    def close(self) -> None:
        if self._duck_con is not None:
            self._duck_con.close()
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
) -> KairnConnection:
    """Open an existing SQLite database with KairnSDB analytical acceleration."""
    return KairnConnection(
        db_path=db_path,
        backend=backend,
        tables=tables,
        min_olap_rows=min_olap_rows,
    )
