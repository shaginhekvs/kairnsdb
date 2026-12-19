# Python Quickstart & 1-Line Swap-In / Swap-Out for Existing SQLite

The fastest way to try **KairnSDB** is directly from **Python** on an **existing SQLite `.db` file**—zero schema migration, zero Parquet exports, and **zero lock-in**.

## 1-Line Swap In (and 1-Line Swap Out)

Because KairnSDB never modifies your SQLite `.db` file format and exposes a DB-API-compatible `.connect()` / `.execute()` / `.fetchall()` / `.fetchone()` interface, you can **swap it in with 1 line** and **swap it right back out** at any time:

```diff
- import sqlite3
+ import kairnsdb as sqlite3   # <-- 1-line swap-in (revert to swap back out!)

  conn = sqlite3.connect("my_existing_app.db")

  # Existing analytical SQL runs 25x-300x faster on Plane 2 (0 WAL read-marks!)
  rows = conn.execute("""
      SELECT category, COUNT(*), SUM(amount)
      FROM orders
      WHERE created_at >= 20240101
      GROUP BY category ORDER BY 3 DESC LIMIT 10
  """).fetchall()

  # Existing OLTP writes still go straight to untouched SQLite WAL
  conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", (999999, "books", 29.99, 20240615))
  conn.commit()
```

### Why Swap-Out Is 100% Lossless
- **Untouched `.db` file**: All durable state lives in your standard SQLite B-tree + WAL file. Plane 1's Arrow/BitPacked columnar cache is purely an in-process derived acceleration tier.
- **Zero lock-in**: Removing KairnSDB (reverting `import kairnsdb as sqlite3` back to `import sqlite3`, or relinking stock `libsqlite3` in C/C++) leaves your database 100% readable by every SQLite CLI, ORM, and backup tool.
- **Coexists with unmodified apps**: Other processes using stock `sqlite3` can continue reading/writing the same `.db` file; KairnSDB checks `PRAGMA data_version` and refreshes automatically.

## 1. Install from PyPI

```bash
pip install kairnsdb            # DataFusion Substrait backend included
pip install "kairnsdb[duckdb]"  # Optional: also install DuckDB backend
```

## 2. Explicit Backend Selection (Optional)

You can also pass `backend="datafusion"` (native Substrait, default) or `backend="duckdb"` (vectorized Arrow) directly:

```python
import kairnsdb

# Open your existing SQLite database — zero migration, zero schema changes
with kairnsdb.connect("my_existing_app.db", backend="datafusion") as conn:
    # 1. Analytical SQL runs lock-free on Plane 2 (DataFusion Substrait) with 0 WAL read-marks
    top_categories = conn.execute("""
        SELECT category, COUNT(*) AS n, SUM(amount) AS total_rev
        FROM orders
        WHERE created_at >= 20240101
        GROUP BY category
        ORDER BY total_rev DESC
        LIMIT 10
    """).fetchall()
    for cat, n, rev in top_categories:
        print(f"{cat}: {n:,} orders, ${rev:,.2f}")

    # 2. OLTP writes still go straight to SQLite WAL untouched!
    conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", (999999, "books", 29.99, 20240615))
    conn.commit()  # Refresh decoupled snapshot after commit
```

## 3. Swap Backends in One Argument

Switch between **Apache DataFusion** (native Substrait, 34/34 coverage) and **DuckDB** (vectorized Arrow) without touching a single line of SQL:

```python
# Native Substrait execution (Apache DataFusion)
conn = kairnsdb.connect("analytics.db", backend="datafusion")

# Or vectorized DuckDB Arrow execution
conn = kairnsdb.connect("analytics.db", backend="duckdb")
```

## 4. What Happens to Existing SQLite Features?

KairnSDB is **fail-closed by design**:
- **Open transactions (`conn.sqlite.in_transaction`)**: Reads inside an uncommitted write transaction automatically route to SQLite so you always see your own uncommitted writes (RYOW).
- **External writers**: KairnSDB checks `PRAGMA data_version` before serving analytical queries and refreshes automatically when another process commits to the `.db` file.
- **SQLite-specific syntax (`RECURSIVE` CTEs, `TOTAL()`, `GLOB`, small tables)**: Automatically falls back to Stock SQLite with **0 silent divergences**.
- **Existing SQLite tools & readers**: Because KairnSDB never alters the `.db` file format, any existing `sqlite3` CLI, ORM, or third-party tool continues reading the exact same file normally.

## 5. Accelerating Real-World Existing SQLite Files (e.g., NVIDIA `nsys` Traces)

```python
# Exported via: nsys export --type=sqlite profile.nsys-rep
with kairnsdb.connect("profile.sqlite", backend="duckdb") as conn:
    # Run the exact official `nsys stats` cuda_gpu_kern_sum query:
    # Indexed SQLite: 6,101.3 ms -> KairnSDB-DataFusion: 40.98 ms (148.9x) -> KairnSDB-DuckDB: 20.22 ms (301.7x)!
    rows = conn.execute("""
        SELECT s.value AS kernel_name,
               COUNT(*) AS instances,
               SUM(k.end - k.start) / 1e6 AS total_ms
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        GROUP BY s.value
        ORDER BY total_ms DESC
        LIMIT 15
    """)
    for name, count, ms in rows:
        print(f"{ms:8.2f} ms | {count:7d}x | {name}")
```

## 6. Moving to Native C++20 (`LtapConnection`)

When you need sub-millisecond post-WAL CDC (`sqlite3_preupdate_hook` + `sqlite3_wal_hook`), our isolated Two-Tier `BumpArena`/EBR allocator, persistent Apple Metal UMA kernels, or the **87 KB** `KairnSDB-Micro` embedded engine, see **[Getting Started (C++20)](getting_started.md)**.
