# tests/fuzz/ — Grammar-Based SQLite SQL Fuzzer & Differential Oracles

## Purpose
Continuously stress-tests KairnSDB's router, semantic lowering (`rewrite_sqlite_semantics`), and Plane 2 backends against Stock SQLite WAL across randomized SQLite SQL queries plus SQLancer TLP (Ternary Logic Partitioning) and NoREC (Non-Optimizing Reference Engine Construction) oracles.

## How to Run
```bash
make fuzz
# or directly:
bench/engine-bakeoff/.venv/bin/python tests/fuzz/sqlite_fuzzer.py
```

## Contributing New Grammar Categories or Oracles
1. Add new query generators to `tests/fuzz/sqlite_fuzzer.py` when adding support for new SQL constructs (e.g., window frames, JSON functions, date/time ops, or new backend plugins).
2. Whenever the fuzzer uncovers a divergence:
   - Fix the semantic lowering or fail-closed router rule in `src/compiler/ltap_router.cpp` (or the backend plugin).
   - Add a minimal permanent regression test in `tests/test_sqlite_ltap.cpp`.
   - Re-run `make fuzz` to verify **0 silent divergences** before opening a PR.
