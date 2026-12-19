# paper/ — Research Manuscript & Evidence Provenance

## Files
- `main.tex` & `references.bib`: Two-column LaTeX manuscript (author: **Keshav Singh**). Compiled via `tectonic` to `main.pdf` and `kairn_paper.pdf`.
- `index.html`: Offline HTML export with verified numerical parity against `main.pdf`.
- `scripts/generate_arch_fig.py`: Generates zero-crossing orthogonal Figure 1 (`figures/fig_architecture.pdf/.png`).
- `scripts/generate_figures.py`: Generates Figures 2–5 directly from verified JSON/log outputs in `bench/` and writes `manifest.json`.
- `claims.json`, `manifest.json`, `pdf-build.json`: Claim-to-evidence provenance ledgers.

## Editing Rules
1. **Zero Fabricated Numbers**: Every figure and table number must trace directly to a verified artifact in `bench/` or `tla/` recorded in `claims.json`.
2. **Explain Concepts Before Use**: Define specialized APIs, database hooks, or hardware primitives in plain language at first mention.
3. **Zero-Crossing Diagrams**: Use straight orthogonal connectors outside boxes with zero text overlap.
4. **Visual QA**: After any LaTeX or figure edit, recompile via `make paper`, render modified pages to PNG, and visually inspect them before committing.
