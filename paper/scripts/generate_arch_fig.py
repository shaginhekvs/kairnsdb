#!/usr/bin/env python3
"""
Generates Figure 1: Zero-Crossing Orthogonal Two-Plane SQLite-LTAP Architecture Schematic.
Layout aligns Plane 2 directly beneath Application + Shim (so arrows 4 and 6 are straight vertical)
and Plane 1 directly beneath Stock SQLite Engine (so arrow 3 is straight vertical and arrow 5 is
straight horizontal). Zero arrow crossings, zero text overlap.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

FIG_DIR = Path("/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/paper/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10.8, 5.2))
ax.set_xlim(0, 104)
ax.set_ylim(0, 52)
ax.axis("off")


def box(x, y, w, h, title, body, fc="#FFFFFF", ec="#334155", title_c="#0F172A", lw=1.25):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top",
            fontsize=8.4, fontweight="bold", color=title_c, family="serif", zorder=3)
    if body:
        ax.text(x + w / 2, y + (h - 2.3) / 2, body, ha="center", va="center",
                fontsize=7.2, color="#334155", family="serif", linespacing=1.28, zorder=3)


def badge(x, y, num, color="#1B6CA8"):
    c = Circle((x, y), 1.35, facecolor=color, edgecolor="white", linewidth=1.1, zorder=6)
    ax.add_patch(c)
    ax.text(x, y, str(num), ha="center", va="center", fontsize=7.6,
            fontweight="bold", color="white", zorder=7)


def arrow(x1, y1, x2, y2, color="#334155", ls="-", lw=1.45):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4",
                                color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
                zorder=4)


# ============================================================================
# Zero-Crossing Orthogonal Layout:
#   Top Row:     Application -> C-API Shim -> Stock SQLite Engine
#   Bottom-Left: Plane 2 (under App + Shim: straight vertical arrows 4 & 6)
#   Bottom-Right: Plane 1 (under SQLite: straight vertical arrow 3, straight horizontal arrow 5)
# ============================================================================
fig, ax = plt.subplots(figsize=(10.8, 5.2))
ax.set_xlim(0, 104)
ax.set_ylim(0, 52)
ax.axis("off")

# Top Row
box(2, 39.2, 25, 10.5, "Application (SQLite SQL)",
    "Standard sqlite3 C-API\nprepare / bind / step / column_*",
    fc="#FFFFFF", ec="#0F172A")

box(34, 39.2, 31, 10.5, "C-API Shim & Cost/Safety Router",
    "Savepoint CDC Stack | 3-Tier Type Guard\nDirty-Txn & External-Writer Fail-Closed",
    fc="#FEF3C7", ec="#D97706", title_c="#92400E")

box(72, 39.2, 30, 10.5, "Stock SQLite Engine (OLTP)",
    "Untouched B-Tree + WAL (Bounded PASSIVE)\nFast-Path DML, Point Lookups & Fallback",
    fc="#FEE2E2", ec="#C0392B", title_c="#991B1B")

# Bottom-Left: Plane 2 (title placed cleanly at bottom-center so vertical arrows 6 & 4 never touch text!)
p2 = FancyBboxPatch((2, 1.5), 47.5, 30.0, boxstyle="round,pad=0.35,rounding_size=1.2",
                    facecolor="#F0FDF4", edgecolor="#2E8B57", linewidth=1.35, linestyle="--", zorder=1)
ax.add_patch(p2)
ax.text(25.75, 2.5, "Plane 2: Pluggable Substrait Execution (OlapEngineVTable C-ABI)",
        ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#14532D", family="serif", zorder=3)

box(4.0, 19.8, 43.5, 9.2, "OlapEngineVTable C-ABI (dlopen)",
    "get_capabilities()  |  compile_substrait()  |  execute(SnapshotToken)  |  cancel()",
    fc="#DCFCE7", ec="#2E8B57", title_c="#14532D")

box(4.0, 5.8, 13.4, 10.4, "DataFusion\n(Primary)", "Rust C-ABI\n34/34 Substrait",
    fc="#FFFFFF", ec="#2E8B57")
box(19.05, 5.8, 13.4, 10.4, "DuckDB 2.0\n(Secondary)", "C++ C-ABI\n34/34 SQL",
    fc="#FFFFFF", ec="#2E8B57")
box(34.1, 5.8, 13.4, 10.4, "Metal / SIMD\n(Peer)", "16KB UMA ZC\nNEON / AVX",
    fc="#F5F3FF", ec="#7C3AED", title_c="#5B21B6")

arrow(10.7, 19.5, 10.7, 16.5, color="#2E8B57")
arrow(25.75, 19.5, 25.75, 16.5, color="#2E8B57")
arrow(40.8, 19.5, 40.8, 16.5, color="#7C3AED")

p1 = FancyBboxPatch((55.5, 1.5), 46.5, 30.0, boxstyle="round,pad=0.35,rounding_size=1.2",
                    facecolor="#EFF6FF", edgecolor="#1B6CA8", linewidth=1.35, linestyle="--", zorder=1)
ax.add_patch(p1)
ax.text(78.75, 2.5, "Plane 1: Shared LTAP Storage, Memory & Compaction (Always-On)",
        ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A", family="serif", zorder=3)

box(57.2, 17.8, 13.2, 11.2, "Atomic\nManifest", "Lock-Free EBR\nSnapshotToken\n0 WAL Marks",
    fc="#DBEAFE", ec="#1B6CA8", title_c="#1E3A8A")

box(72.3, 17.8, 13.6, 11.2, "L0 Arrow +\nL1 BitPacked", "16KB UMA Buf\nDeleteVector\n5-Bit Masks",
    fc="#FFFFFF", ec="#1B6CA8")

box(87.8, 17.8, 12.6, 11.2, "Post-WAL\nCDC Ring", "wal_hook\nMPSC Ring\nQoS UTILITY",
    fc="#FFFFFF", ec="#1B6CA8")

box(57.2, 5.8, 43.2, 8.8, "Two-Tier Isolated Allocator (Zero Coupling to SQLite Heap)",
    "Tier 1: Per-Thread 2 MB BumpArena (O(1) Reset)  |  Tier 2: Lock-Free EBR Pool\nHard Memory Cap (Spill @ 85%)  |  16 KB Apple Silicon UMA Alignment",
    fc="#FFFFFF", ec="#1B6CA8", title_c="#1E3A8A")

# Plane 1 internal straight arrows (Right -> Left + dotted Up from Allocator)
arrow(87.5, 23.4, 86.2, 23.4, color="#1B6CA8")
arrow(72.0, 23.4, 70.7, 23.4, color="#1B6CA8")
arrow(63.8, 14.9, 63.8, 17.5, color="#1B6CA8", ls=":")
arrow(79.1, 14.9, 79.1, 17.5, color="#1B6CA8", ls=":")

# ============================================================================
# OUTER NUMBERED FLOW ARROWS (1..6) — ALL 100% STRAIGHT ORTHOGONAL, ZERO CROSSINGS!
# ============================================================================
# (1) Application -> C-API Shim (straight right)
arrow(27.3, 44.45, 33.7, 44.45, color="#0F172A")
badge(30.5, 46.8, 1, "#0F172A")

# (2) C-API Shim -> Stock SQLite Engine (straight right)
arrow(65.3, 44.45, 71.7, 44.45, color="#C0392B")
badge(68.5, 46.8, 2, "#C0392B")

# (3) Stock SQLite Engine -> Plane 1 Post-WAL CDC Ring (straight down!)
arrow(94.1, 38.9, 94.1, 29.3, color="#1B6CA8")
badge(96.4, 35.3, 3, "#1B6CA8")

# (4) C-API Shim -> Plane 2 OlapEngineVTable (straight down!)
arrow(41.0, 38.9, 41.0, 29.3, color="#2E8B57")
badge(43.3, 35.3, 4, "#2E8B57")

# (5) Plane 1 Atomic Manifest -> Plane 2 OlapEngineVTable (straight left!)
arrow(56.9, 24.4, 47.9, 24.4, color="#1B6CA8")
badge(52.5, 26.8, 5, "#1B6CA8")

# (6) Plane 2 OlapEngineVTable -> Application (straight up, dashed!)
arrow(14.5, 29.3, 14.5, 38.9, color="#2E8B57", ls="--")
badge(12.2, 35.3, 6, "#2E8B57")

fig.tight_layout(pad=0.2)
fig.savefig(FIG_DIR / "fig_architecture.pdf")
fig.savefig(FIG_DIR / "fig_architecture.png", dpi=220)
plt.close(fig)
print("Generated clean zero-crossing orthogonal fig_architecture.pdf/.png")
