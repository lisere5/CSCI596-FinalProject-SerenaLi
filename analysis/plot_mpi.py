#!/usr/bin/env python3
"""Multi-GPU (MPI+OpenMP+CUDA) scaling figures from results/mpi_scaling.csv.

Usage (from the repo root):
    python3 analysis/plot_mpi.py [results/mpi_scaling.csv]

Writes docs/figures/fig7_mpi_scaling.png and fig8_mpi_balance.png and prints the
speedup / efficiency table quoted in the README. Uses whatever GPU counts are
present; layouts (nodes x GPUs per node) are told apart by marker fill:
filled = one node, hollow = several nodes (MPI between nodes).
"""
import csv, math, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = sys.argv[1] if len(sys.argv) > 1 else "results/mpi_scaling.csv"
OUT = "docs/figures"
WEAK_BASE_N = 131072          # weak scaling: N = 131072 * sqrt(GPUs), NHBIN 2000

INK, INK2, GRID, AXIS, IDEAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8f8f8f"
CASE = {  # (N, NHBIN): (label, color, marker)   colors: sequential blue ramp steps
    (131072, 2000):  ("N = 131K, 2K bins (shared)",  "#519ced", "o"),
    (262144, 2000):  ("N = 262K, 2K bins (shared)",  "#0e3d7e", "s"),
    (262144, 50000): ("N = 262K, 50K bins (global)", "#2370cd", "^"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# ---- data: keep the last row for each (N, NHBIN, nodes, gpus_per_node) ----
R = {}
for r in csv.DictReader(open(CSV)):
    # Scaling needs identical GPUs: skip mixed-GPU runs (gpu = "A+B", from the debug
    # partition) and rows written before the cross-node timing fix, where rank 0's
    # wait inside MPI_Reduce was counted as combine time (combine >> real reduction).
    if "+" in r["gpu"] or float(r["combine_ms"]) > 0.1 * float(r["compute_ms"]):
        print("skipping", r["N"], r["NHBIN"], f'{r["nodes"]}x{r["gpus_per_node"]}', r["gpu"])
        continue
    k = (int(r["N"]), int(r["NHBIN"]), int(r["nodes"]), int(r["gpus_per_node"]))
    R[k] = {"gpus": int(r["gpus"]), "step": float(r["step_ms"]), "combine": float(r["combine_ms"]),
            "kmin": float(r["kernel_min_ms"]), "kmax": float(r["kernel_max_ms"]),
            "policy": r["policy"], "ok": r["pairs_ok"] == "yes"}
GPUS = sorted({v["gpus"] for v in R.values()})

def runs(n, nh):
    """[(gpus, nodes, row)] for one problem, sorted by GPU count."""
    return sorted((v["gpus"], k[2], v) for k, v in R.items() if k[:2] == (n, nh))

def base(n, nh):
    one = [v for g, _, v in runs(n, nh) if g == 1]
    return one[0]["step"] if one else None

def weak_n(g):
    return round(WEAK_BASE_N * math.sqrt(g))

def weak_runs():
    return sorted((v["gpus"], k[2], v) for k, v in R.items()
                  if k[1] == 2000 and k[0] == weak_n(v["gpus"]))

def layout(nodes, g):
    return f"{nodes} node{'s' if nodes > 1 else ''} × {g // nodes} GPU"

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)

def gpu_axis(ax):
    ax.set_xticks(GPUS)
    ax.set_xlim(0.6, max(GPUS) + 0.4)
    ax.set_xlabel("GPUs (A40)")

# ---- Fig 7: strong-scaling speedup (left) and weak-scaling time (right) ----
def fig7():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    a.plot([1, max(GPUS)], [1, max(GPUS)], ls="--", lw=1.2, color=IDEAL, zorder=1)
    xm = 1 + 0.55 * (max(GPUS) - 1)
    a.text(xm + 0.05, xm - 0.05, "ideal (linear)", color=INK2, fontsize=8.5, va="top", ha="left")
    for (n, nh), (lab, col, mk) in CASE.items():
        t1 = base(n, nh)
        rr = runs(n, nh)
        if not t1 or not rr:
            continue
        one_node = [(g, t1 / v["step"]) for g, nodes, v in rr if nodes == 1]
        multi = [(g, t1 / v["step"]) for g, nodes, v in rr if nodes > 1]
        if one_node:
            a.plot(*zip(*one_node), color=col, marker=mk, label=lab, zorder=3)
        if multi:
            a.plot(*zip(*multi), ls="none", color=col, marker=mk, mfc="white", mew=1.8, zorder=4)
    a.plot([], [], ls="none", marker="o", color=INK2, label="filled: 1 node")
    a.plot([], [], ls="none", marker="o", color=INK2, mfc="white", mew=1.8, label="hollow: 2 nodes")
    gpu_axis(a); a.set_yticks(GPUS); a.set_ylim(0.6, max(GPUS) + 0.4)
    a.set_ylabel("Speedup over 1 GPU")
    a.set_title("Strong scaling (same problem)")
    a.legend(fontsize=8, loc="upper left")

    w = weak_runs()
    t1 = [v["step"] for g, _, v in w if g == 1]
    if w and t1:
        b.axhline(t1[0], ls="--", lw=1.2, color=IDEAL, zorder=1)
        b.text(max(GPUS) + 0.35, t1[0], "ideal (flat)", color=INK2, fontsize=8.5, va="bottom", ha="right")
        one_node = [(g, v["step"]) for g, nodes, v in w if nodes == 1]
        multi = [(g, v["step"]) for g, nodes, v in w if nodes > 1]
        col = "#1757ac"
        if one_node:
            b.plot(*zip(*one_node), color=col, marker="o", zorder=3)
        if multi:
            b.plot(*zip(*multi), ls="none", color=col, marker="o", mfc="white", mew=1.8, zorder=4)
        for g, nodes, v in w:
            b.annotate(f"N = {weak_n(g)//1000}K", (g, v["step"]), xytext=(0, -16),
                       textcoords="offset points", ha="center", fontsize=8, color=INK2)
        b.set_ylim(0, t1[0] * 1.4)
    gpu_axis(b)
    b.set_ylabel("Time per histogram (ms)")
    b.set_title("Weak scaling (N ∝ √GPUs, 2K bins)")
    save(fig, "fig7_mpi_scaling.png")

# ---- Fig 8: per-GPU kernel time, fastest vs slowest GPU, vs perfect split ----
def fig8():
    n, nh = 262144, 2000
    rr = [(g, nodes, v) for g, nodes, v in runs(n, nh) if g > 1]
    t1 = base(n, nh)
    if not rr or not t1:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.7 * len(rr)))
    labels = []
    for y, (g, nodes, v) in enumerate(rr):
        ax.plot([v["kmin"], v["kmax"]], [y, y], color=AXIS, lw=3, zorder=2, solid_capstyle="round")
        ax.plot(v["kmin"], y, "o", color="#519ced", ms=9, zorder=3, label="fastest GPU" if y == 0 else None)
        ax.plot(v["kmax"], y, "o", color="#0e3d7e", ms=9, zorder=3, label="slowest GPU" if y == 0 else None)
        ax.plot(t1 / g, y, "|", color=INK, ms=16, mew=2, zorder=4, label="1-GPU time ÷ GPUs" if y == 0 else None)
        ax.annotate(f"idle {100*(1 - v['kmin']/v['kmax']):.0f}%", (v["kmax"], y), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
        labels.append(f"{g} GPUs\n{layout(nodes, g)}")
    ax.set_yticks(range(len(rr)), labels, fontsize=8.5)
    ax.set_ylim(-0.6, len(rr) - 0.4)
    ax.set_xlim(0, max(v["kmax"] for _, _, v in rr) * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kernel time per GPU (ms)")
    ax.set_title("Load balance: equal pairs per GPU, unequal time (N = 262K, 2K bins)")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32 - 0.1 / len(rr)))
    save(fig, "fig8_mpi_balance.png")

def summary():
    print("\n-- numbers for the README --")
    print("  strong scaling: N NHBIN layout  step_ms  speedup  efficiency  combine_ms  idle%  ok")
    for (n, nh) in CASE:
        t1 = base(n, nh)
        for g, nodes, v in runs(n, nh):
            s = t1 / v["step"] if t1 else float("nan")
            print(f"  {n:7d} {nh:6d} {layout(nodes, g):16s} {v['step']:9.1f} {s:6.2f}x {100*s/g:6.1f}% "
                  f"{v['combine']:8.3f} {100*(1-v['kmin']/v['kmax']):5.0f}%  {v['ok']}")
    w = weak_runs()
    t1 = [v["step"] for g, _, v in w if g == 1]
    print("  weak scaling:")
    for g, nodes, v in w:
        print(f"  N={weak_n(g):7d} {layout(nodes, g):16s} {v['step']:9.1f} ms  efficiency "
              f"{100*t1[0]/v['step']:.1f}%" if t1 else "")

if __name__ == "__main__":
    fig7(); fig8(); summary()
