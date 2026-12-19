# CLAUDE.md — KairnSDB

Read [AGENTS.md](AGENTS.md) first for the full contributor guide, architecture boundaries, non-negotiable safety invariants, common contribution recipes, and PR verification checklist.

When working inside a specific subsystem, also read that folder's local `AGENTS.md` (`include/`, `src/`, `plugins/`, `tests/`, `tests/fuzz/`, `tla/`, `bench/`, or `paper/`) before making changes.

## Quick Commands

```bash
make build           # Build C++20 core + plugins
make test            # Run C++ unit/dual-plugin suite + KairnSDB-Micro oracle
make fuzz            # Run SQLite SQL grammar fuzzer + TLP/NoREC oracles
make coverage        # Check llvm-cov line coverage (>=90% target)
make paper           # Recompile paper/main.pdf and paper/kairnsdb_paper.pdf
```
