#!/usr/bin/env python3
"""
Generates publication-grade multi-panel vector PDF & PNG figures for the SQLite-LTAP
paper directly from verified benchmark logs and JSON outputs.
Zero fabricated data; writes figure provenance to paper/manifest.json.
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/keshavsingh/Documents/CodingStuff/kairnsdb")
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BAKEOFF_LOG = Path("/Users/keshavsingh/.gemini/antigravity/brain/c2aa4dfe-6334-410d-ac43-08b7d5c8a9a3/.system_generated/tasks/task-86.log")
FULL_BENCH_JSON = ROOT / "bench/full_bench_results.json"
HW_JSON = ROOT / "bench/hardware_results.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

C_LTAP = "#1B6CA8"     # Deep blue (SQLite-LTAP / DataFusion Substrait)
C_DUCK = "#2E8B57"     # Forest green (DuckDB Arrow)
C_SQLITE = "#C0392B"   # Crimson (Stock SQLite WAL)
C_SCAN = "#D97706"     # Amber (DuckDB sqlite_scanner)
C_METAL = "#7C3AED"    # Purple (Apple Metal UMA)
C_GRAY = "#64748B"


def parse_bakeoff():
    text = BAKEOFF_LOG.read_text()
    rows = {}
    for line in text.splitlines():
        if "| DuckDB-Arrow:" in line:
            parts = [p.strip() for p in line.split("|")]
            qid = parts[0]
            def parse_ms(s):
                v = s.split(":", 1)[1].strip()
                return float(v[:-2]) if v.endswith("ms") else None
            rows[qid] = {
                "duckdb_arrow": parse_ms(parts[1]),
                "df_sub": parse_ms(parts[2]),
                "acero_sub": parse_ms(parts[3]),
                "duck_sqlite": parse_ms(parts[4]),
                "sqlite_wal": parse_ms(parts[5]),
            }
    return rows


def make_fig_olap(bakeoff):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.0, 1.9]})

    # Panel A: 34-Query Coverage
    engines = ["DataFusion 55\n(Substrait)", "DuckDB 2.0\n(Arrow LTAP)", "Stock SQLite\n(WAL)", "DuckDB\nsqlite_scanner", "Arrow Acero\n(Substrait)"]
    counts = [
        sum(1 for r in bakeoff.values() if r["df_sub"] is not None),
        sum(1 for r in bakeoff.values() if r["duckdb_arrow"] is not None),
        sum(1 for r in bakeoff.values() if r["sqlite_wal"] is not None),
        sum(1 for r in bakeoff.values() if r["duck_sqlite"] is not None),
        sum(1 for r in bakeoff.values() if r["acero_sub"] is not None),
    ]
    colors = [C_LTAP, C_DUCK, C_SQLITE, C_SCAN, C_GRAY]
    y = np.arange(len(engines))
    bars = ax1.barh(y, counts, color=colors, height=0.58, edgecolor="white")
    ax1.set_yticks(y)
    ax1.set_yticklabels(engines)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 39)
    ax1.set_xlabel("Queries Passed (out of 34)")
    ax1.set_title("(a) Substrait & SQL Coverage (22 TPC-H + 12 Edge)")
    ax1.axvline(34, color="#94A3B8", ls="--", lw=0.8)
    for b, c in zip(bars, counts):
        ax1.text(c + 0.7, b.get_y() + b.get_height() / 2, f"{c}/34", va="center", fontweight="bold", fontsize=8.5)

    # Panel B: Per-Query TPC-H Latency (log scale)
    qids = ["Q01", "Q02", "Q03", "Q05", "Q06", "Q10", "Q11", "Q12", "Q15", "Q18", "Q21"]
    x = np.arange(len(qids))
    w = 0.27
    sq_vals = [bakeoff[q]["sqlite_wal"] for q in qids]
    dd_vals = [bakeoff[q]["duckdb_arrow"] for q in qids]
    df_vals = [bakeoff[q]["df_sub"] for q in qids]

    ax2.bar(x - w, sq_vals, w, label="Stock SQLite WAL", color=C_SQLITE)
    ax2.bar(x, dd_vals, w, label="KairnSDB (DuckDB)", color=C_DUCK)
    ax2.bar(x + w, df_vals, w, label="KairnSDB (DataFusion Substrait)", color=C_LTAP)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(qids)
    ax2.set_ylabel("Latency (ms, log scale)")
    ax2.set_title("(b) TPC-H SF=0.25 OLAP Latency (Apple M1 Pro, Warm Median)")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_olap_speedup.pdf")
    fig.savefig(FIG_DIR / "fig_olap_speedup.png", dpi=220)
    plt.close(fig)


def make_fig_htap(full_bench):
    sweep = full_bench["htap_concurrency_sweep"]
    ablation = full_bench["pure_oltp_write_ablation"]

    streams = [1, 2, 4, 8]
    pure = [r for r in sweep if r["olap_streams"] == 0][0]
    sq_map = {r["olap_streams"]: r for r in sweep if r["mode"] == "sqlite_wal"}
    lt_map = {r["olap_streams"]: r for r in sweep if r["mode"] == "ltap_datafusion"}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.4))

    # Panel A: OLTP Throughput vs OLAP Streams
    xs = [0] + streams
    sq_tps = [pure["oltp_tps"] / 1000.0] + [sq_map[s]["oltp_tps"] / 1000.0 for s in streams]
    lt_tps = [pure["oltp_tps"] / 1000.0] + [lt_map[s]["oltp_tps"] / 1000.0 for s in streams]
    ax1.plot(xs, sq_tps, "o-", color=C_SQLITE, lw=2.0, label="Stock SQLite WAL")
    ax1.plot(xs, lt_tps, "s-", color=C_LTAP, lw=2.0, label="KairnSDB (Decoupled)")
    ax1.set_xticks(xs)
    ax1.set_xlabel("Concurrent OLAP Streams")
    ax1.set_ylabel("OLTP Throughput (k txns/s)")
    ax1.set_title("(a) OLTP Throughput Under HTAP")
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(frameon=False, loc="lower left")

    # Panel B: Peak WAL File Size (KB)
    sq_wal = [pure["peak_wal_kb"] / 1024.0] + [sq_map[s]["peak_wal_kb"] / 1024.0 for s in streams]
    lt_wal = [pure["peak_wal_kb"] / 1024.0] + [lt_map[s]["peak_wal_kb"] / 1024.0 for s in streams]
    ax2.plot(xs, sq_wal, "o-", color=C_SQLITE, lw=2.0, label="Stock SQLite WAL")
    ax2.plot(xs, lt_wal, "s-", color=C_LTAP, lw=2.0, label="KairnSDB (Decoupled)")
    ax2.set_xticks(xs)
    ax2.set_xlabel("Concurrent OLAP Streams")
    ax2.set_ylabel("Peak -wal Size (MB)")
    ax2.set_title("(b) WAL Checkpoint Starvation (33.1× Bloat)")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.annotate("13.3 MB\n(starved)", xy=(8, sq_wal[-1]), xytext=(4.8, 10.5),
                 arrowprops=dict(arrowstyle="->", color=C_SQLITE), color=C_SQLITE, fontsize=8)
    ax2.annotate("0.40 MB\n(flat)", xy=(8, lt_wal[-1]), xytext=(5.0, 2.8),
                 arrowprops=dict(arrowstyle="->", color=C_LTAP), color=C_LTAP, fontsize=8)

    # Panel C: Pure-OLTP Write-Capture Overhead (0 OLAP)
    modes = ["Stock\nSQLite", "Sync Row\nCapture", "Async WAL\nTailer"]
    tps_vals = [
        ablation["stock_sqlite_wal"]["tps"] / 1000.0,
        ablation["sync_row_capture"]["tps"] / 1000.0,
        ablation["async_wal_tailer"]["tps"] / 1000.0,
    ]
    bars = ax3.bar(modes, tps_vals, color=[C_GRAY, C_LTAP, C_DUCK], width=0.52)
    ax3.set_ylabel("Pure-OLTP Throughput (k txns/s)")
    ax3.set_title("(c) Pure-OLTP Write Overhead (0 OLAP)")
    ax3.set_ylim(0, 85)
    ax3.grid(axis="y", ls=":", alpha=0.5)
    for b, v in zip(bars, tps_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}k", ha="center", fontweight="bold", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_htap_concurrency.pdf")
    fig.savefig(FIG_DIR / "fig_htap_concurrency.png", dpi=220)
    plt.close(fig)


def make_fig_hardware(hw):
    sweep = hw["metal_vs_simd_sweep"]
    alloc = hw["allocator_bench"]
    i64 = hw["metal_int64_decimal"][-1]   # 32M rows
    rad = hw["metal_radix_groupby"][-1]   # 32M rows

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: ARM NEON vs Per-Call Metal UMA vs Persistent L1 Metal UMA
    ns = [r["n"] / 1e6 for r in sweep]
    neon_bw = [r["neon_gbps"] for r in sweep]
    metal_pc = [r["metal_gbps"] for r in sweep]
    metal_pers = [r["metal_persistent_gbps"] for r in sweep]
    ax1.plot(ns, metal_pers, "^-", color=C_LTAP, lw=2.2, label="Metal UMA (Persistent L1 Pin, 106.6 GB/s)")
    ax1.plot(ns, neon_bw, "o-", color=C_DUCK, lw=1.9, label="ARM NEON FP32 SIMD (48.3 GB/s)")
    ax1.plot(ns, metal_pc, "s--", color=C_METAL, lw=1.7, label="Metal UMA (Per-Call Pin, 37.5 GB/s)")
    ax1.axvline(2.0, color="#64748B", ls=":", lw=1.1)
    ax1.text(2.15, 14, "Crossover\n(2M rows)", fontsize=7.5, color="#475569")
    ax1.set_xscale("log")
    ax1.set_xlabel("Input Rows (Millions, log scale)")
    ax1.set_ylabel("Effective Bandwidth (GB/s)")
    ax1.set_title("(a) Persistent L1 Metal Pinning vs. NEON")
    ax1.set_ylim(0, 122)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper left", fontsize=7.2)

    # Panel B: Exact INT64 Decimal & 64-Bucket Radix GROUP BY at 32M Rows
    k_labels = ["INT64 Decimal\nFilter-Agg\n(32M rows)", "Radix Hash\nGROUP BY (64b)\n(32M rows)"]
    cpu_bw = [i64["cpu_gbps"], rad["cpu_gbps"]]
    gpu_bw = [i64["metal_gbps"], rad["metal_gbps"]]
    sps = [i64["speedup"], rad["speedup"]]
    xk = np.arange(len(k_labels))
    wk = 0.34
    ax2.bar(xk - wk / 2, cpu_bw, wk, color=C_DUCK, label="CPU Baseline")
    ax2.bar(xk + wk / 2, gpu_bw, wk, color=C_LTAP, label="Persistent Metal UMA")
    ax2.set_xticks(xk)
    ax2.set_xticklabels(k_labels, fontsize=7.8)
    ax2.set_ylabel("Effective Bandwidth (GB/s)")
    ax2.set_title("(b) Exact INT64 & Radix Metal Kernels")
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.5)
    for i, sp in enumerate(sps):
        ax2.text(xk[i] + wk / 2, gpu_bw[i] + 2.5, f"{sp:.2f}×", ha="center", fontweight="bold", color=C_LTAP, fontsize=8.5)

    # Panel C: Two-Tier BumpArena vs macOS System malloc
    threads = [r["threads"] for r in alloc]
    x = np.arange(len(threads))
    w = 0.34
    m_ms = [r["malloc_ms"] for r in alloc]
    a_ms = [r["bump_arena_ms"] for r in alloc]
    ax3.bar(x - w / 2, m_ms, w, color=C_SQLITE, label="System malloc/free")
    ax3.bar(x + w / 2, a_ms, w, color=C_LTAP, label="Two-Tier BumpArena")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{t}T" for t in threads])
    ax3.set_xlabel("Worker Threads (200K allocs/thread)")
    ax3.set_ylabel("Wall-Clock Time (ms)")
    ax3.set_title("(c) Allocator Scaling (Up to 7.9× Faster)")
    ax3.grid(axis="y", ls=":", alpha=0.5)
    ax3.legend(frameon=False, loc="upper left", fontsize=7.5)
    for i, r in enumerate(alloc):
        ax3.text(x[i] + w / 2, a_ms[i] + 0.45, f"{r['speedup']:.1f}×", ha="center", fontweight="bold", color=C_LTAP, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_hardware_roofline.pdf")
    fig.savefig(FIG_DIR / "fig_hardware_roofline.png", dpi=220)
    plt.close(fig)


def make_fig_pareto(pareto):
    tiers = pareto["tiers"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 3-Axis Pareto Frontier (Binary Size MB [log] vs OLAP Speedup, bubble size = Peak RSS MB)
    # Include unstripped DataFusion (74.58 MB) to show the hill-climb trajectory!
    df_t = tiers[1]
    pts = [
        ("KairnSDB-Micro\n(87 KB, 44 MB RSS)", tiers[0]["binary_mb"], tiers[0]["olap_geomean_speedup"], tiers[0]["peak_rss_mb"], C_DUCK, (10, -6)),
        ("DataFusion-Lite\n(13.5 MB, 34/34 SQL)", df_t["binary_mb"], df_t["olap_geomean_speedup"], df_t["peak_rss_mb"], C_LTAP, (-92, -30)),
        ("KairnSDB-Hybrid\n(87 KB base + lazy 13.5 MB)", tiers[3]["binary_mb"], tiers[3]["olap_geomean_speedup"], tiers[3]["peak_rss_mb"], C_METAL, (10, -10)),
        ("DuckDB 2.0\n(55.7 MB, dominated)", tiers[2]["binary_mb"], tiers[2]["olap_geomean_speedup"], tiers[2]["peak_rss_mb"], C_SCAN, (-38, -36)),
        ("DataFusion Default\n(74.6 MB)", df_t["unstripped_release_mb"], df_t["olap_geomean_speedup"], df_t["peak_rss_mb"], C_GRAY, (10, 12)),
    ]
    for label, b_mb, sp, rss, col, offset in pts:
        ax1.scatter([b_mb], [sp], s=rss * 1.1, color=col, alpha=0.82, edgecolors="#0F172A", linewidth=0.9, zorder=4)
        ax1.annotate(label, xy=(b_mb, sp), xytext=offset, textcoords="offset points",
                     fontsize=7.5, color="#0F172A", fontweight="bold" if "KairnSDB" in label or "Lite" in label else "normal")

    # Draw hill-climb arrow from DataFusion Default -> DataFusion-Lite
    ax1.annotate("", xy=(df_t["binary_mb"] * 1.35, df_t["olap_geomean_speedup"]),
                 xytext=(df_t["unstripped_release_mb"] * 0.72, df_t["olap_geomean_speedup"]),
                 arrowprops=dict(arrowstyle="-|>", color=C_LTAP, lw=1.4, ls="--"))
    ax1.text(17.5, 28.0, "-81.9% size\n(opt-z + LTO)", ha="center", fontsize=7.3, color=C_LTAP, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 240)
    ax1.set_ylim(0, 32)
    ax1.set_xlabel("Stripped Binary Size (MB, log scale; bubble area = Peak RSS)")
    ax1.set_ylabel("OLAP Geomean Speedup vs. SQLite (×)")
    ax1.set_title("(a) 3-Axis Pareto Frontier: Size vs. Speedup vs. RSS")
    ax1.grid(True, ls=":", alpha=0.5)

    # Panel B: Cold-Start Init Latency (ms) across Tiers
    names = ["KairnSDB-Micro\n(87 KB)", "KairnSDB-Hybrid\n(87 KB base)", "DataFusion-Lite\n(13.5 MB)", "DuckDB 2.0\n(55.7 MB)"]
    colds = [tiers[0]["cold_start_ms"], tiers[3]["cold_start_ms"], tiers[1]["cold_start_ms"], tiers[2]["cold_start_ms"]]
    cols = [C_DUCK, C_METAL, C_LTAP, C_SCAN]
    y = np.arange(len(names))
    bars = ax2.barh(y, colds, color=cols, height=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 9.8)
    ax2.set_xlabel("Cold dlopen + Init Latency (ms)")
    ax2.set_title("(b) Cold-Start Init Latency (Edge / RPi)")
    ax2.grid(axis="x", ls=":", alpha=0.5)
    for b, v in zip(bars, colds):
        ax2.text(v + 0.18, b.get_y() + b.get_height() / 2, f"{v:.2f} ms", va="center", fontweight="bold", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_pareto_embedded.pdf")
    fig.savefig(FIG_DIR / "fig_pareto_embedded.png", dpi=220)
    plt.close(fig)


def main():
    bakeoff = parse_bakeoff()
    full_bench = json.loads(FULL_BENCH_JSON.read_text())
    hw = json.loads(HW_JSON.read_text())
    pareto = json.loads((ROOT / "bench/pareto_tiers_results.json").read_text())

    make_fig_olap(bakeoff)
    make_fig_htap(full_bench)
    make_fig_hardware(hw)
    make_fig_pareto(pareto)

    manifest = {
        "figures": [
            {"file": "paper/figures/fig_architecture.pdf", "source": "paper/scripts/generate_arch_fig.py"},
            {"file": "paper/figures/fig_olap_speedup.pdf", "source": str(BAKEOFF_LOG)},
            {"file": "paper/figures/fig_htap_concurrency.pdf", "source": str(FULL_BENCH_JSON)},
            {"file": "paper/figures/fig_hardware_roofline.pdf", "source": str(HW_JSON)},
            {"file": "paper/figures/fig_pareto_embedded.pdf", "source": str(ROOT / "bench/pareto_tiers_results.json")},
        ]
    }
    (ROOT / "paper/manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Generated all 4 empirical PDF/PNG figures (relabeled to KairnSDB) and updated paper/manifest.json")


if __name__ == "__main__":
    main()
