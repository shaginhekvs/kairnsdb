# paper/ — Research Manuscript & Evidence Provenance

## Structure
- `main.tex` & `references.bib`: Two-column LaTeX manuscript (compiled via `tectonic` to `main.pdf` and `kairnsdb_paper.pdf`).
- `index.html`: Offline HTML export kept numerically synchronized with `main.pdf`.
- `scripts/generate_arch_fig.py`: Generates zero-crossing orthogonal Figure 1 (`figures/fig_architecture.pdf/.png`).
- `scripts/generate_figures.py`: Generates empirical Figures 2–5 directly from verified JSON outputs in `bench/` and updates `manifest.json`.
- `claims.json`, `manifest.json`, `pdf-build.json`: Evidence provenance ledgers mapping every quantitative claim to raw logs.

## Editing & PR Rules
1. **Zero Fabricated Numbers**: Every figure, table, and prose number must trace to a verified artifact in `bench/` or `tla/` registered in `claims.json`.
2. **Explain New Concepts First**: Briefly define specialized APIs, database hooks, or hardware primitives in plain language at first mention.
3. **Portable Design First**: Describe the cross-platform architecture first; clearly frame OS/hardware-specific features (e.g., Apple Silicon 16 KB pages, Metal UMA, macOS QoS, CUDA/NPU) as optional optimizations.
4. **Separate Benchmarks from Downstream Apps**: Distinguish standard benchmark speedups from downstream application case studies in the Abstract, Introduction, and Evaluation; keep low-level negative findings in Evaluation/Discussion rather than the Abstract.
5. **Keep Scope Sections Synchronized**: Whenever adding new scale factors, workloads, or resolved next steps, update `Experimental Boundaries`, `Limitations`, and `Next Steps` in the same PR.
6. **Zero-Crossing Diagrams & Visual QA**: Route diagram connectors orthogonally outside boxes; after any LaTeX or figure edit, run `make paper`, render modified PDF pages to PNG, and visually inspect them before committing.
