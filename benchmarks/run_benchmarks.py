#!/usr/bin/env python3
"""Reproducible Performance Benchmark Harness for ParGrid.

Measures:
  1. MPI Row-Row Matrix Multiplication (P = 1, 2, 4, 8 across Small..Very Large + skewed)
  2. MPI Column-Row Matrix Multiplication (P = 1, 2, 4, 8 across Small..Very Large + skewed)
  3. MPI Parallel Bitonic Sort (P = 1, 2, 4, 8 across N = 2^14 .. 2^22)
  4. MapReduce Row-Row vs MPI Row-Row Matrix Multiplication comparison

Verifies every single benchmark output checksum against the sequential baseline.
Saves raw CSV results to benchmarks/results/.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
RESULTS = ROOT / "benchmarks" / "results"
MR_RUNNER = ROOT / "src" / "mapreduce" / "run_mapreduce.py"


def run_cmd_json(cmd):
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def median_run(cmd, repeats: int):
    runs = [run_cmd_json(cmd) for _ in range(repeats)]
    # Pick run with median total_s
    runs.sort(key=lambda r: r["total_s"])
    med = runs[len(runs) // 2].copy()
    med["total_s"] = round(statistics.median(r["total_s"] for r in runs), 6)
    med["compute_s"] = round(statistics.median(r["compute_s"] for r in runs), 6)
    med["comm_s"] = round(statistics.median(r["comm_s"] for r in runs), 6)
    med["comm_pct"] = round(100.0 * med["comm_s"] / med["total_s"], 2) if med["total_s"] > 0 else 0.0
    return med


def mpi_prefix(np: int):
    cpus = os.cpu_count() or 1
    cmd = ["mpirun"]
    if np > cpus:
        cmd.append("--oversubscribe")
    cmd.extend(["-np", str(np)])
    return cmd


def benchmark_matmul_mpi(procs, repeats: int):
    configs = [
        ("Small (256x256)", 256, 256, 256),
        ("Medium (512x512)", 512, 512, 512),
        ("Large (768x768)", 768, 768, 768),
        ("Very Large (1024x1024)", 1024, 1024, 1024),
        ("Skewed Tall (2048x128x512)", 2048, 128, 512),
        ("Skewed Wide (128x2048x512)", 128, 2048, 512),
    ]
    rows = []
    for label, m, n, p in configs:
        seq = median_run(
            [str(BUILD / "matmul_seq"), "--gen", str(m), str(n), str(p), "--seed", "42", "--bench"],
            repeats,
        )
        print(f"[MatMul] {label}: seq={seq['total_s']:.4f}s (checksum={seq['checksum']})")

        for algo_name, bin_name in [
            ("mpi_row_row", "matmul_row_row"),
            ("mpi_col_row", "matmul_col_row"),
        ]:
            t1 = None
            for np in procs:
                cmd = mpi_prefix(np) + [
                    str(BUILD / bin_name),
                    "--gen", str(m), str(n), str(p),
                    "--seed", "42", "--bench",
                ]
                res = median_run(cmd, repeats)
                assert res["checksum"] == seq["checksum"], (
                    f"Checksum mismatch for {algo_name} {label} P={np}"
                )
                if np == 1:
                    t1 = res["total_s"]
                speedup = t1 / res["total_s"] if res["total_s"] > 0 else 0.0
                efficiency = speedup / np
                rows.append({
                    "algorithm": algo_name,
                    "size_label": label,
                    "m": m,
                    "n": n,
                    "p": p,
                    "procs": np,
                    "seq_s": seq["total_s"],
                    "total_s": res["total_s"],
                    "compute_s": res["compute_s"],
                    "comm_s": res["comm_s"],
                    "comm_pct": res["comm_pct"],
                    "speedup": round(speedup, 3),
                    "efficiency": round(efficiency, 3),
                })
                print(
                    f"  {algo_name:12s} P={np}: {res['total_s']:.4f}s "
                    f"(S={speedup:.2f}x, E={efficiency:.2f}, comm={res['comm_pct']:.1f}%)"
                )
    out_csv = RESULTS / "matmul_mpi_benchmarks.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_csv}")


def benchmark_bitonic_mpi(procs, repeats: int):
    configs = [
        ("Small (2^16 = 65K)", 1 << 16),
        ("Medium (2^18 = 262K)", 1 << 18),
        ("Large (2^20 = 1.05M)", 1 << 20),
        ("Very Large (2^22 = 4.19M)", 1 << 22),
    ]
    rows = []
    for label, N in configs:
        seq = median_run(
            [str(BUILD / "bitonic_seq"), "--gen", str(N), "--seed", "42", "--bench"],
            repeats,
        )
        print(f"[Bitonic] {label}: seq={seq['total_s']:.4f}s (checksum={seq['checksum']})")
        t1 = None
        for np in procs:
            cmd = mpi_prefix(np) + [
                str(BUILD / "bitonic_sort"),
                "--gen", str(N), "--seed", "42", "--bench",
            ]
            res = median_run(cmd, repeats)
            assert res["checksum"] == seq["checksum"], f"Bitonic checksum mismatch N={N} P={np}"
            if np == 1:
                t1 = res["total_s"]
            speedup = t1 / res["total_s"] if res["total_s"] > 0 else 0.0
            efficiency = speedup / np
            rows.append({
                "algorithm": "mpi_bitonic",
                "size_label": label,
                "N": N,
                "procs": np,
                "seq_s": seq["total_s"],
                "total_s": res["total_s"],
                "compute_s": res["compute_s"],
                "comm_s": res["comm_s"],
                "comm_pct": res["comm_pct"],
                "speedup": round(speedup, 3),
                "efficiency": round(efficiency, 3),
            })
            print(
                f"  bitonic_mpi  P={np}: {res['total_s']:.4f}s "
                f"(S={speedup:.2f}x, E={efficiency:.2f}, comm={res['comm_pct']:.1f}%)"
            )
    out_csv = RESULTS / "bitonic_mpi_benchmarks.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_csv}")


def benchmark_mpi_vs_mapreduce(procs):
    configs = [
        ("64x64", 64, 64, 64),
        ("128x128", 128, 128, 128),
        ("256x256", 256, 256, 256),
        ("384x384", 384, 384, 384),
    ]
    rows = []
    for label, m, n, p in configs:
        # Generate shared matrix file so MPI & MapReduce run on exact same dataset
        import random
        rng = random.Random(42)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(f"{m} {n} {p}\n")
            for _ in range(m):
                tf.write(" ".join(str(rng.randint(-10, 10)) for _ in range(n)) + "\n")
            for _ in range(n):
                tf.write(" ".join(str(rng.randint(-10, 10)) for _ in range(p)) + "\n")
            tpath = tf.name
        try:
            for np in procs:
                mpi_res = run_cmd_json(
                    mpi_prefix(np) + [str(BUILD / "matmul_row_row"), "--input", tpath, "--bench"]
                )
                mr_res = run_cmd_json(
                    [sys.executable, str(MR_RUNNER), "--input", tpath, "--mappers", str(np), "--bench"]
                )
                assert mpi_res["checksum"] == mr_res["checksum"], (
                    f"MPI vs MapReduce checksum mismatch on {label}"
                )
                rows.append({
                    "size_label": label,
                    "m": m,
                    "n": n,
                    "p": p,
                    "workers": np,
                    "mpi_total_s": mpi_res["total_s"],
                    "mpi_comm_pct": mpi_res["comm_pct"],
                    "mr_total_s": mr_res["total_s"],
                    "mr_map_s": mr_res["map_s"],
                    "mr_shuffle_s": mr_res["shuffle_s"],
                    "mr_reduce_s": mr_res["reduce_s"],
                })
                print(
                    f"[MPI vs MR] {label} W={np}: MPI={mpi_res['total_s']:.4f}s | "
                    f"MR={mr_res['total_s']:.4f}s (map={mr_res['map_s']:.4f}s, shuf={mr_res['shuffle_s']:.4f}s)"
                )
        finally:
            os.unlink(tpath)

    out_csv = RESULTS / "matmul_mpi_vs_mr.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ParGrid benchmark suite")
    parser.add_argument("--procs", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    benchmark_matmul_mpi(args.procs, args.repeats)
    benchmark_bitonic_mpi(args.procs, args.repeats)
    benchmark_mpi_vs_mapreduce(args.procs)


if __name__ == "__main__":
    main()
