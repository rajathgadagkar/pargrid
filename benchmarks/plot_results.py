#!/usr/bin/env python3
"""Generate publication-quality performance plots for ParGrid."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
PLOTS = ROOT / "docs" / "plots"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "legend.frameon": True,
})


def load_csv(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot_matmul_scaling():
    rows = load_csv(RESULTS / "matmul_mpi_benchmarks.csv")
    square_labels = [
        "Small (256x256)",
        "Medium (512x512)",
        "Large (768x768)",
        "Very Large (1024x1024)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    algos = [
        ("mpi_row_row", "MPI Row-Row MatMul", axes[0]),
        ("mpi_col_row", "MPI Column-Row MatMul", axes[1]),
    ]
    colors = ["#2563eb", "#059669", "#d97706", "#dc2626"]
    markers = ["o", "s", "^", "D"]

    for algo, title, (ax_s, ax_e) in algos:
        by_size = defaultdict(list)
        for r in rows:
            if r["algorithm"] == algo and r["size_label"] in square_labels:
                by_size[r["size_label"]].append(r)

        procs = sorted({int(r["procs"]) for r in rows})
        ax_s.plot(procs, procs, "k--", alpha=0.5, label="Ideal Linear")
        ax_e.axhline(1.0, color="k", linestyle="--", alpha=0.5, label="Ideal Efficiency")

        for idx, lbl in enumerate(square_labels):
            pts = sorted(by_size[lbl], key=lambda x: int(x["procs"]))
            if not pts:
                continue
            xs = [int(p["procs"]) for p in pts]
            sp = [float(p["speedup"]) for p in pts]
            ef = [float(p["efficiency"]) for p in pts]
            ax_s.plot(xs, sp, marker=markers[idx], color=colors[idx], linewidth=2, label=lbl)
            ax_e.plot(xs, ef, marker=markers[idx], color=colors[idx], linewidth=2, label=lbl)

        ax_s.set_title(f"{title} — Speedup vs P")
        ax_s.set_xlabel("MPI Processes (P)")
        ax_s.set_ylabel("Speedup S(P) = T₁ / Tₚ")
        ax_s.set_xticks(procs)
        ax_s.legend(fontsize=8)

        ax_e.set_title(f"{title} — Parallel Efficiency vs P")
        ax_e.set_xlabel("MPI Processes (P)")
        ax_e.set_ylabel("Efficiency E(P) = S(P) / P")
        ax_e.set_xticks(procs)
        ax_e.set_ylim(0, 1.15)
        ax_e.legend(fontsize=8)

    fig.tight_layout()
    out = PLOTS / "matmul_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def plot_comm_vs_comp():
    mat_rows = load_csv(RESULTS / "matmul_mpi_benchmarks.csv")
    bit_rows = load_csv(RESULTS / "bitonic_mpi_benchmarks.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Row-Row 1024x1024
    # Panel 2: Col-Row 1024x1024
    # Panel 3: Bitonic 2^22
    panels = [
        (axes[0], [r for r in mat_rows if r["algorithm"] == "mpi_row_row" and "1024x1024" in r["size_label"]],
         "MPI Row-Row (1024×1024)"),
        (axes[1], [r for r in mat_rows if r["algorithm"] == "mpi_col_row" and "1024x1024" in r["size_label"]],
         "MPI Column-Row (1024×1024)"),
        (axes[2], [r for r in bit_rows if "2^22" in r["size_label"]],
         "MPI Bitonic Sort (N = 2²²)"),
    ]

    for ax, subset, title in panels:
        subset = sorted(subset, key=lambda r: int(r["procs"]))
        labels = [f"P={r['procs']}" for r in subset]
        comp = [float(r["compute_s"]) * 1000.0 for r in subset]
        comm = [float(r["comm_s"]) * 1000.0 for r in subset]
        x = np.arange(len(labels))
        ax.bar(x, comp, label="Computation (ms)", color="#2563eb", alpha=0.88)
        ax.bar(x, comm, bottom=comp, label="MPI Communication (ms)", color="#f97316", alpha=0.88)
        for i, (c, m) in enumerate(zip(comp, comm)):
            tot = c + m
            pct = (100.0 * m / tot) if tot > 0 else 0.0
            ax.text(i, tot * 1.02, f"{pct:.1f}%\ncomm", ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Time (ms)")
        ax.legend(fontsize=8)

    fig.suptitle("Computation vs. MPI Communication Breakdown", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS / "comm_vs_comp_breakdown.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def plot_bitonic_scaling():
    rows = load_csv(RESULTS / "bitonic_mpi_benchmarks.csv")
    labels = sorted({r["size_label"] for r in rows}, key=lambda l: next(int(r["N"]) for r in rows if r["size_label"] == l))
    procs = sorted({int(r["procs"]) for r in rows})
    colors = ["#2563eb", "#059669", "#d97706", "#dc2626"]
    markers = ["o", "s", "^", "D"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.plot(procs, procs, "k--", alpha=0.5, label="Ideal Linear")
    ax2.axhline(1.0, color="k", linestyle="--", alpha=0.5, label="Ideal Efficiency")

    for idx, lbl in enumerate(labels):
        pts = sorted([r for r in rows if r["size_label"] == lbl], key=lambda x: int(x["procs"]))
        xs = [int(p["procs"]) for p in pts]
        sp = [float(p["speedup"]) for p in pts]
        ef = [float(p["efficiency"]) for p in pts]
        ax1.plot(xs, sp, marker=markers[idx], color=colors[idx], linewidth=2, label=lbl)
        ax2.plot(xs, ef, marker=markers[idx], color=colors[idx], linewidth=2, label=lbl)

    ax1.set_title("MPI Bitonic Sort — Speedup vs P")
    ax1.set_xlabel("MPI Processes (P)")
    ax1.set_ylabel("Speedup S(P)")
    ax1.set_xticks(procs)
    ax1.legend(fontsize=8)

    ax2.set_title("MPI Bitonic Sort — Efficiency vs P")
    ax2.set_xlabel("MPI Processes (P)")
    ax2.set_ylabel("Efficiency E(P)")
    ax2.set_xticks(procs)
    ax2.set_ylim(0, 1.15)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = PLOTS / "bitonic_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def plot_row_vs_col_skewed():
    rows = load_csv(RESULTS / "matmul_mpi_benchmarks.csv")
    shapes = [
        ("Skewed Tall (2048x128x512)", "Tall (2048×128 × 128×512)"),
        ("Skewed Wide (128x2048x512)", "Wide (128×2048 × 2048×512)"),
        ("Very Large (1024x1024)", "Square (1024×1024)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    for ax, (key, title) in zip(axes, shapes):
        rr = sorted([r for r in rows if r["algorithm"] == "mpi_row_row" and r["size_label"] == key], key=lambda x: int(x["procs"]))
        cr = sorted([r for r in rows if r["algorithm"] == "mpi_col_row" and r["size_label"] == key], key=lambda x: int(x["procs"]))
        xs = [int(r["procs"]) for r in rr]
        ax.plot(xs, [float(r["total_s"]) * 1000 for r in rr], "o-", color="#2563eb", linewidth=2, label="Row-Row (Bcast B + Gatherv C)")
        ax.plot(xs, [float(r["total_s"]) * 1000 for r in cr], "s-", color="#dc2626", linewidth=2, label="Col-Row (Scatterv A,B + Reduce C)")
        ax.set_title(title)
        ax.set_xlabel("MPI Processes (P)")
        ax.set_ylabel("Total Runtime (ms)")
        ax.set_xticks(xs)
        ax.legend(fontsize=8)

    fig.suptitle("Row-Row vs. Column-Row Sensitivity to Matrix Aspect Ratio", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS / "row_vs_col_aspect_ratio.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def plot_mpi_vs_mapreduce():
    rows = load_csv(RESULTS / "matmul_mpi_vs_mr.csv")
    # Compare at 4 workers across sizes, and across worker counts at 384x384
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    w4 = [r for r in rows if int(r["workers"]) == 4]
    labels = [r["size_label"] for r in w4]
    x = np.arange(len(labels))
    w = 0.35
    ax1.bar(x - w / 2, [float(r["mpi_total_s"]) * 1000 for r in w4], w, label="MPI Row-Row (C++, P=4)", color="#2563eb")
    ax1.bar(x + w / 2, [float(r["mr_total_s"]) * 1000 for r in w4], w, label="MapReduce Row-Row (Streaming, M=4)", color="#10b981")
    ax1.set_yscale("log")
    ax1.set_title("MPI vs. MapReduce Row-Row Runtime (P = M = 4)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Runtime (ms, log scale)")
    ax1.legend(fontsize=8)

    s384 = sorted([r for r in rows if r["size_label"] == "384x384"], key=lambda r: int(r["workers"]))
    ws = [int(r["workers"]) for r in s384]
    ax2.bar(
        np.arange(len(ws)),
        [float(r["mr_map_s"]) * 1000 for r in s384],
        label="Map Phase (ms)",
        color="#10b981",
    )
    ax2.bar(
        np.arange(len(ws)),
        [float(r["mr_shuffle_s"]) * 1000 for r in s384],
        bottom=[float(r["mr_map_s"]) * 1000 for r in s384],
        label="Shuffle/Sort (ms)",
        color="#f59e0b",
    )
    ax2.bar(
        np.arange(len(ws)),
        [float(r["mr_reduce_s"]) * 1000 for r in s384],
        bottom=[(float(r["mr_map_s"]) + float(r["mr_shuffle_s"])) * 1000 for r in s384],
        label="Reduce Phase (ms)",
        color="#ef4444",
    )
    ax2.set_title("MapReduce Stage Breakdown (384×384)")
    ax2.set_xticks(np.arange(len(ws)))
    ax2.set_xticklabels([f"M={w}" for w in ws])
    ax2.set_ylabel("Time (ms)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = PLOTS / "mpi_vs_mapreduce_matmul.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_matmul_scaling()
    plot_comm_vs_comp()
    plot_bitonic_scaling()
    plot_row_vs_col_skewed()
    plot_mpi_vs_mapreduce()


if __name__ == "__main__":
    main()
