# AGENTS.md — KairnSDB Contributor & Agent Guide

Welcome to **KairnSDB** — a decoupled, zero-ETL embedded HTAP architecture that keeps SQLite's SQL layer and WAL OLTP engine untouched while bridging analytical queries to swappable CPU, GPU, and NPU backends over a pure C-ABI (`OlapEngineVTable` + Substrait + Arrow C Data Interface).

This guide is for both **human contributors** and **coding agents**. Each subsystem directory has a focused local `AGENTS.md` with module-specific recipes and invariants:

| Directory | What Lives Here & When to Read It |
| :--- | :--- |
| `include/AGENTS.md` | Public C-ABI (`OlapEngineVTable`, Arrow C Data Interface) & allocator/EBR headers |
| `src/AGENTS.md` | Plane 1 storage, fail-closed router, SQLite semantic lowering, and C-API shim |
| `plugins/AGENTS.md` | Swappable Plane 2 plugins & step-by-step recipe for adding a CPU/GPU/NPU backend |
| `tests/AGENTS.md` | C++ unit/integration tests, TPC-H SF=1 parity, and coverage requirements |
| `tests/fuzz/AGENTS.md` | Grammar-based SQLite SQL fuzzer & SQLancer TLP/NoREC differential oracles |
| `tla/AGENTS.md` | Formal TLA+ Snapshot Isolation, EBR, and crash-recovery model checking |
| `bench/AGENTS.md` | Adding/running reproducible TPC-H, CH-benCHmark, `nsys`, hardware, and Pareto benchmarks |
| `paper/AGENTS.md` | Updating the manuscript, figures, HTML export, and claim provenance |

## Quick Start for Contributors

```bash
make build           # Build C++20 core + DuckDB + Metal/SIMD + KairnSDB-Micro
make test            # Run C++ unit/dual-plugin suite + KairnSDB-Micro differential oracle
make datafusion-lite # Build size-optimized Rust DataFusion Substrait C-ABI plugin
make fuzz            # Run grammar-based SQLite SQL fuzzer + TLP/NoREC oracles
make test-sf1        # Run full 22-query TPC-H SF=1 parity test
make coverage        # Generate llvm-cov line/function coverage reports
make paper           # Recompile paper/main.pdf and paper/kairnsdb_paper.pdf
```

## Architecture Boundaries (Strict Two-Plane Separation)

1. **Frontend C-API Shim (`src/shim/`, `src/compiler/`)**: Intercepts SQL at `sqlite3_prepare_v2`/`v3`. Never use SQLite `xBestIndex` virtual tables for analytical acceleration (SQLite cannot push joins or aggregations into `xBestIndex`).
2. **Plane 1 — Shared LTAP Storage, Allocator & Compaction (`src/storage/`, `include/ltap_allocator.hpp`)**: Owns post-WAL CDC, savepoint-safe staging, page-aligned L0 Arrow deltas (4 KB portable default; 16 KB on Apple Silicon for optional Metal UMA zero-copy), MVCC `DeleteVector`, L1 BitPacked segments, isolated `BumpArena` + `EpochManager` (EBR), and bounded `PASSIVE` WAL checkpoints.
3. **Plane 2 — Pluggable Execution Backends (`plugins/`)**: Loaded dynamically via `dlopen` using `sqlite_ltap_plugin_init` returning `OlapEngineVTable`. Data crosses the boundary zero-copy via `ArrowArrayStream` and immutable `SnapshotToken`s. **Never add backend-specific `#ifdef`s inside `src/`.**

## Common Contribution Recipes

- **Add a new CPU, GPU, or NPU backend**: See `plugins/AGENTS.md`. Implement `OlapEngineVTable` in a new folder under `plugins/<name>/`, advertise capabilities via `OlapCapabilities`, and fail closed from `compile_*` for unsupported operators.
- **Fix a SQLite SQL semantic edge case**: Add a lowering rule in `src/compiler/ltap_router.cpp` (`rewrite_sqlite_semantics`) or a fail-closed router guard, add a permanent regression test in `tests/test_sqlite_ltap.cpp`, and verify with `make fuzz`.
- **Add a platform optimization (Linux/Windows/ARM/GPU)**: Keep the portable default path clean and guard OS/hardware-specific fast paths (e.g., `SCHED_BATCH`, AVX-512, CUDA, Metal UMA, CoreML/NPU) behind clean compile-time platform checks without changing `include/sqlite_olap_plugin.h`.
- **Add a benchmark or case study**: Add a reproducible script under `bench/` emitting structured JSON, update `paper/claims.json` if cited in the manuscript, and keep large generated datasets/venvs gitignored.

## Non-Negotiable Safety Invariants

Every PR touching `include/`, `src/`, or `plugins/` must preserve these invariants:

1. **Fail-Closed Soundness**: If type safety, snapshot freshness, or SQLite semantic equivalence is uncertain, route to stock SQLite—never return a silently wrong result.
2. **Savepoint & Statement Rollback**: Track `SAVEPOINT`/`RELEASE`/`ROLLBACK TO` and discard failed statement deltas on `sqlite3_step` error (`sqlite3_preupdate_hook` does not fire on savepoint rollbacks).
3. **Post-WAL Commit Publish**: Stage deltas before commit; publish strictly after WAL append (`sqlite3_wal_hook`).
4. **Structural Mutations & Multi-Process Writers**: Fail closed on `WITHOUT ROWID`; invalidate segments on `VACUUM`/DDL; check `PRAGMA data_version` to fail closed on external writers.
5. **Bounded Checkpointing & Zero Split-Brain**: Keep `sqlite3_wal_autocheckpoint(db, 0)` disabled and drive `PASSIVE` checkpoints strictly up to `durable_lsn` (`ckptFrame <= manifestDurable <= walDurable`).
6. **Dirty Open Transactions**: Route `!sqlite3_get_autocommit(db)` reads to SQLite to preserve read-your-own-writes and avoid deadlocks.
7. **Bind Type Drift**: Detect bound storage-class changes across `sqlite3_reset` and fail closed to SQLite.
8. **NUL-Terminated Text & Cancellation**: Materialize Arrow UTF-8 slices into statement-owned NUL-terminated scratch; wire `sqlite3_interrupt` to `OlapEngineVTable::cancel`.
9. **3-Tier Dynamic Typing**: `STRICT` tables, per-segment 5-bit storage-class homogeneity masks (`|x| < 2^53` for `INT+REAL`), `NaN -> NULL` normalization, and fail-closed fallback on incompatible mixed types.

## Pull Request Checklist

- [ ] `make test` passes with 0 failures and 0 differential divergences.
- [ ] New bug fixes or SQL features include a permanent regression test in `tests/`.
- [ ] `make fuzz` reports 0 silent divergences if compiler, router, or plugin execution changed.
- [ ] Core C++20 (`include/`, `src/`) and `plugins/micro_simd/` maintain ≥90% line coverage (`make coverage`).
- [ ] C-ABI headers (`include/arrow_c_data.h`, `include/sqlite_olap_plugin.h`) remain binary-compatible unless `SQLITE_LTAP_PLUGIN_ABI_VERSION` is bumped across all plugins.
- [ ] No temporary DBs, `.venv/`, datasets, or build outputs are staged for commit.
