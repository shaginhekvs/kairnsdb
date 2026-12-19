# AGENTS.md — Kairn Repository Guide

This file is the authoritative context for coding agents and human contributors working in **Kairn**. Subsystem-specific invariants live in each folder's local `AGENTS.md`:

- `include/AGENTS.md` — C-ABI stability, 16 KB UMA page alignment, Two-Tier Allocator & EBR contracts
- `src/AGENTS.md` — Plane 1 LTAP storage, Fail-Closed Router, and Savepoint-Safe C-API Shim invariants
- `plugins/AGENTS.md` — Swappable Plane 2 plugins (`micro_simd`, `datafusion`, `duckdb`, `metal_simd`)
- `tests/AGENTS.md` — Dual-plugin assertions, differential oracle, and LLVM coverage gates
- `tla/AGENTS.md` — TLA+ Snapshot Isolation, EBR, and crash-recovery model checking
- `bench/AGENTS.md` — Reproducible TPC-H, HTAP, Metal/NEON roofline, and Pareto benchmarks
- `paper/AGENTS.md` — Manuscript build, figure generation, and claim-provenance rules

## Architecture Overview (Strict Two-Plane Separation)

1. **Frontend C-API Shim (`src/shim/`, `src/compiler/`)**: Intercepts SQL at `sqlite3_prepare_v2`/`v3`. Never use SQLite `xBestIndex` virtual tables for multi-table joins or aggregations (SQLite cannot push joins/aggregates down).
2. **Plane 1 — Shared LTAP Storage, Memory & Compaction (`src/storage/`, `include/ltap_allocator.hpp`)**: Owns post-WAL CDC (`sqlite3_wal_hook`), savepoint-safe staging, 16 KB page-aligned L0 Arrow deltas, MVCC `DeleteVector`, L1 BitPacked segments, Two-Tier `BumpArena` + `EpochManager` (EBR), and bounded `PASSIVE` WAL checkpointing.
3. **Plane 2 — Pluggable Substrait Execution (`plugins/`)**: Loaded dynamically via `dlopen` using `sqlite_ltap_plugin_init` returning `OlapEngineVTable`. Exchanged data uses the standard Apache Arrow C Data Interface (`ArrowArrayStream`) and `SnapshotToken`.

## Non-Negotiable Safety Invariants (Adversarial Audit)

Never regress any of these 10 verified invariants:
1. **Savepoint & Statement Rollback**: Track `SAVEPOINT`/`RELEASE`/`ROLLBACK TO` and discard failed statement deltas on `sqlite3_step` error (`preupdate_hook` does not fire on savepoint rollbacks).
2. **Post-WAL Commit Publish**: Stage deltas before commit, publish strictly after WAL append (`sqlite3_wal_hook`).
3. **Structural Mutations & Multi-Process Writers**: Reject `WITHOUT ROWID`; invalidate segments on `VACUUM`/DDL; check `PRAGMA data_version` to fail-closed on external writers.
4. **Zero Per-Txn Metadata Writes**: Use native WAL frame/salt watermarks; never write a metadata B-tree row on every OLTP transaction.
5. **Bounded Checkpointing**: Disable `sqlite3_wal_autocheckpoint(db, 0)` and drive `PASSIVE` checkpoints strictly up to `durable_lsn`.
6. **No Split-Brain Durability**: Gate Manifest durability on WAL fsync (`manifestDurable <= walDurable`).
7. **Dirty Open Transactions**: Unconditionally route `!sqlite3_get_autocommit(db)` reads to SQLite (prevents RYOW violation and deadlock).
8. **Bind Type Drift**: Detect storage-class drift across `sqlite3_reset` and fail-closed to SQLite.
9. **Arrow UTF-8 NUL-Termination & Cancellation**: Copy active string slices into statement-owned NUL-terminated scratch; wire `sqlite3_interrupt` to `OlapEngineVTable::cancel`.
10. **3-Tier Dynamic Typing Soundness**: `STRICT` tables, per-segment 5-bit storage-class homogeneity masks (`|x| < 2^53` for `INT+REAL`), `NaN -> NULL` normalization, and fail-closed fallback on mixed incompatible types.

## Build, Test & Verification Commands

```bash
make build           # C++20 Release build (core + DuckDB + Metal/SIMD + Kairn-Micro)
make test            # Run 10,325-assertion dual-plugin suite + 200-query Kairn-Micro oracle
make datafusion-lite # Build 13.5 MB stripped Rust DataFusion C-ABI plugin
make coverage        # Run AppleClang llvm-cov reports (core + Kairn-Micro)
make paper           # Recompile paper/main.pdf and paper/kairn_paper.pdf via Tectonic
```
