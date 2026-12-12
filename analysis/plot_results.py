#!/usr/bin/env python3
"""Make the report figures from the benchmark sweep (CPU only).

Usage (from the repo root):
    python3 analysis/plot_results.py [results/sweep_full_15933752.csv] [results/selector_eval.csv]

Writes docs/figures/fig1..fig6 (*.png) and prints the numbers quoted in the README.
Colors: the dataviz reference palette, validated (light mode). Policies use
categorical slots 1-3; input types use slots 7, 5, 6, 4 so they never reuse a
policy color. Every line also has a marker shape and a direct label.
"""
import csv, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

SWEEP = sys.argv[1] if len(sys.argv) > 1 else "results/sweep_full_15933752.csv"
SEL = sys.argv[2] if len(sys.argv) > 2 else "results/selector_eval.csv"
OUT = "docs/figures"
SHMEM_LIMIT_BINS = 101376 // 4   # A40 opt-in shared memory / 4 B per bin = 25344
SELECT_OVERHEAD_MS = 0.22        # measured spread-estimate cost (20,000 samples, N = 64K)

# ---- palette & chrome (references/palette.md, light) ----
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
POLICY = {  # name: (label, color, marker)
    "global":  ("Global atomics", "#257de0", "o"),
    "shared":  ("Shared memory",  "#f47230", "s"),
    "twopass": ("Two-pass",       "#00b894", "^"),
}
CONFIG = {  # name: (label, color, marker)
    "random":    ("Random",    "#6a4ce2", "o"),
    "clustered": ("Clustered", "#ee7fac", "D"),
    "lattice":   ("Lattice",   "#008a17", "s"),
    "posd":      ("pos.d (MD)", "#f2a600", "v"),
}
N_RAMP = {4096: "#84b9f3", 8192: "#519ced", 16384: "#2370cd", 32768: "#1757ac", 65536: "#0e3d7e"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# ---- data ----
T = defaultdict(dict)   # (config, N, NHBIN) -> {policy: median_ms}
EFF = {}                # (config, N, NHBIN) -> eff_bins
for r in csv.DictReader(open(SWEEP)):
    k = (r["config"], int(r["N"]), int(r["NHBIN"]))
    EFF[k] = float(r["eff_bins"])
    if r["status"] == "ok":
        T[k][r["policy"]] = float(r["median_ms"])
NHBINS = sorted({k[2] for k in T})
NS = sorted({k[1] for k in T if k[0] != "posd"})

def series(cfg, n, pol):
    xs = [nh for nh in NHBINS if pol in T.get((cfg, n, nh), {})]
    return xs, [T[(cfg, n, nh)][pol] for nh in xs]

def pairs(n):
    return n * (n - 1) / 2

def bins_fmt(x, _):
    return f"{x/1000:g}K" if x >= 1000 else f"{x:g}"

def ms_fmt(x, _):
    return f"{x:g}"

def log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(ms_fmt))
    ax.yaxis.set_minor_formatter(NullFormatter())

def log_x_bins(ax):
    ax.set_xscale("log")
    ax.set_xticks(NHBINS)
    ax.xaxis.set_major_formatter(FuncFormatter(bins_fmt))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)

def shade_no_shared(ax, label=True):
    ax.axvspan(SHMEM_LIMIT_BINS, NHBINS[-1] * 1.6, color="#efefef", zorder=0, lw=0)
    if label:
        ax.text((SHMEM_LIMIT_BINS * NHBINS[-1] * 1.6) ** 0.5, 0.98, "no shared memory",
                transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="center",
                fontsize=8, color=INK2)
    ax.set_xlim(NHBINS[0] / 1.5, NHBINS[-1] * 1.6)

def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=8.5, color=INK)

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)

# ---- Fig 1: time vs NHBIN, one panel per input (N = 16384) ----
def fig1():
    n = 16384
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    for ax, cfg in zip(axes, CONFIG):
        for pol, (lab, col, mk) in POLICY.items():
            xs, ys = series(cfg, n, pol)
            ax.plot(xs, ys, color=col, marker=mk, label=lab, zorder=3)
        log_x_bins(ax)
        shade_no_shared(ax, label=(cfg == "random"))
        log_y(ax)
        ax.set_title(CONFIG[cfg][0])
        ax.set_xlabel("Histogram bins (NHBIN)")
        ax.tick_params(axis="x", labelsize=8, rotation=45)
    axes[0].set_ylabel("Kernel time (ms, log scale)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(1.0, 1.08))
    fig.suptitle("Kernel time vs. histogram size, N = 16,384 atoms (A40, median of 5)",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.03)
    save(fig, "fig1_time_vs_nhbin.png")

# ---- Fig 2: shared-memory speedup over global atomics ----
def fig2():
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    n = 16384
    for cfg, (lab, col, mk) in CONFIG.items():
        xs = [nh for nh in NHBINS if "shared" in T.get((cfg, n, nh), {})]
        ys = [T[(cfg, n, nh)]["global"] / T[(cfg, n, nh)]["shared"] for nh in xs]
        ax.plot(xs, ys, color=col, marker=mk, label=lab, zorder=3)
    ax.axhline(1, color=AXIS, lw=1, ls="--")
    ax.text(NHBINS[0] / 1.4, 1.15, "1× (no gain)", fontsize=8, color=INK2)
    log_x_bins(ax)
    ax.set_xlim(NHBINS[0] / 1.5, 20000 * 1.5)
    ax.set_ylim(0, 13.5)
    ax.set_xlabel("Histogram bins (NHBIN)")
    ax.set_ylabel("Speedup of B over A\n(A time ÷ B time)")
    ax.set_title("Speedup of B (shared memory) over A (global atomics), N = 16,384")
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "fig2_shared_speedup.png")

# ---- Fig 3: cost per pair vs NHBIN, per policy, one line per N (random) ----
def fig3():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, (pol, (lab, _, mk)) in zip(axes, POLICY.items()):
        for n in NS:
            xs, ys = series("random", n, pol)
            ps = [1e9 * t / pairs(n) for t in ys]   # ms per pair -> picoseconds per pair
            ax.plot(xs, ps, color=N_RAMP[n], marker=mk, markersize=4.5, lw=1.8, zorder=3,
                    label=f"N = {n//1024}K")
        log_x_bins(ax)
        shade_no_shared(ax, label=(pol == "global"))
        log_y(ax)
        ax.set_title(lab)
        ax.set_xlabel("Histogram bins (NHBIN)")
        ax.tick_params(axis="x", labelsize=8, rotation=45)
    axes[0].set_ylabel("Time per pair (ps, log scale)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=5, fontsize=9, bbox_to_anchor=(1.0, 1.08))
    fig.suptitle("Cost per atom pair (random input)",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.03)
    save(fig, "fig3_cost_per_pair.png")

# ---- Fig 4: scaling with N ----
def fig4():
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    nh = 2000
    for pol, (lab, col, mk) in POLICY.items():
        ys = [T[("random", n, nh)][pol] for n in NS]
        ax.plot(NS, ys, color=col, marker=mk, label=lab, zorder=3)
        end_label(ax, NS[-1], ys[-1], lab)
    # N^2 guide through the shared-memory 4K point
    y0 = T[("random", NS[0], nh)]["shared"]
    ax.plot(NS, [y0 * (n / NS[0]) ** 2 for n in NS], color=AXIS, lw=1.2, ls="--", zorder=2)
    ax.annotate("∝ N² guide", (NS[-1], y0 * (NS[-1] / NS[0]) ** 2), xytext=(6, -4),
                textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xscale("log", base=2)
    log_y(ax)
    ax.set_xticks(NS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)//1024}K"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(ms_fmt))
    ax.set_xlim(NS[0] / 1.3, NS[-1] * 2.6)
    ax.set_xlabel("Atoms (N)")
    ax.set_ylabel("Kernel time (ms, log scale)")
    ax.set_title("All three policies scale as N² (random input, NHBIN = 2000)")
    save(fig, "fig4_scaling_vs_n.png")

# ---- Fig 5: beyond the shared-memory limit (NHBIN = 50000) ----
def fig5():
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    nh = 50000
    for cfg, (lab, col, mk) in CONFIG.items():
        ns = [n for n in NS if (cfg, n, nh) in T] if cfg != "posd" else [16384]
        ys = [T[(cfg, n, nh)]["twopass"] / T[(cfg, n, nh)]["global"] for n in ns]
        ax.plot(ns, ys, color=col, marker=mk, label=lab, zorder=3, ms=7 if cfg == "posd" else 6)
        spread = EFF[(cfg, ns[-1], nh)] / nh
        end_label(ax, ns[-1], ys[-1], f"{lab}  (spread {spread:.3g})", dy=12 if cfg == "posd" else 0)
    ax.axhline(1, color=AXIS, lw=1, ls="--")
    ax.text(NS[0] / 1.2, 0.93, "below 1: C faster", fontsize=8, color=INK2, va="top")
    ax.text(NS[0] / 1.2, 1.07, "above 1: A faster", fontsize=8, color=INK2, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)//1024}K"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(NS[0] / 1.3, NS[-1] * 9)
    ax.set_ylim(0.6, 2.2)
    ax.set_xlabel("Atoms (N)")
    ax.set_ylabel("Speedup of A over C\n(C time ÷ A time)")
    ax.set_title("Speedup of A (global atomics) over C (two-pass), NHBIN = 50,000")
    save(fig, "fig5_beyond_limit.png")

# ---- Fig 6: selector vs fixed strategies, total time over the sweep ----
def fig6():
    sel = {(r["config"], int(r["N"]), int(r["NHBIN"])): r["selected"] for r in csv.DictReader(open(SEL))}
    keys = list(T)
    def total(choose, overhead=False):
        return sum(T[k][choose(k)] + (SELECT_OVERHEAD_MS if overhead and "shared" not in T[k] else 0)
                   for k in keys)
    rows = [
        ("Best possible (oracle)", total(lambda k: min(T[k], key=T[k].get))),
        ("Selector (incl. 0.22 ms sampling)", total(lambda k: sel[k], overhead=True)),
        ("Shared if it fits, else global", total(lambda k: "shared" if "shared" in T[k] else "global")),
        ("Always two-pass", total(lambda k: "twopass")),
        ("Always global atomics (A6 approach)", total(lambda k: "global")),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    bars = ax.barh(labels, vals, color="#257de0", height=0.6, zorder=3)
    best = rows[0][1]
    for b, v in zip(bars, vals):
        ax.text(v + 60, b.get_y() + b.get_height() / 2, f"{v:,.0f} ms  ({v/best:.2f}×)",
                va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, max(vals) * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Total kernel time over all 112 sweep cases (ms)")
    ax.set_title("Strategy totals over the sweep (× = relative to the oracle)")
    save(fig, "fig6_selector_totals.png")
    return rows

def summary(rows):
    print("\n-- numbers for the README --")
    for lab, v in rows:
        print(f"  {lab:40s} {v:9.1f} ms")
    best_tp = max((pairs(n) / (T[("random", n, 2000)]["shared"] / 1e3), n) for n in NS)
    print(f"  peak shared throughput (random, NHBIN 2000): {best_tp[0]/1e9:.1f} G pairs/s at N={best_tp[1]}")
    g = [pairs(n) / (T[("random", n, 2000)]["global"] / 1e3) for n in NS]
    print(f"  global throughput (random, NHBIN 2000): {min(g)/1e9:.1f}-{max(g)/1e9:.1f} G pairs/s")

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    summary(fig6())
