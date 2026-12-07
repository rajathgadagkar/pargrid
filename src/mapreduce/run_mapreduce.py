#!/usr/bin/env python3
"""Multi-process Distributed MapReduce Runner for Row-Row Matrix Multiplication.

Emulates the complete Hadoop Streaming execution lifecycle locally across M parallel
mappers and R reducers:
  1. Replicates Matrix B into a per-job Distributed Cache directory.
  2. Horizontally splits Matrix A across M mapper input splits (handles both
     even m % M == 0 and uneven m % M != 0 splits, including m < M).
  3. Launches M independent mapper subprocesses (matmul_mapper.py) in parallel.
  4. Performs key-sorted Shuffle/Sort across intermediate mapper outputs.
  5. Launches reducer subprocess(es) (matmul_reducer.py) to reconstruct Matrix C.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
MAPPER_SCRIPT = SCRIPT_DIR / "matmul_mapper.py"
REDUCER_SCRIPT = SCRIPT_DIR / "matmul_reducer.py"


def fnv1a_64_matrix(rows: List[List[int]]) -> str:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for row in rows:
        for v in row:
            u = v & mask
            h ^= u
            h = (h * 1099511628211) & mask
    return f"{h:x}"


def generate_matrices_matching_cpp(m: int, n: int, p: int, seed: int) -> Tuple[List[List[int]], List[List[int]]]:
    """Generate deterministic integer matrices using Python RNG (standalone)."""
    import random

    rng = random.Random(seed)
    A = [[rng.randint(-10, 10) for _ in range(n)] for _ in range(m)]
    B = [[rng.randint(-10, 10) for _ in range(p)] for _ in range(n)]
    return A, B


def read_matrices_file(path: str) -> Tuple[int, int, int, List[List[int]], List[List[int]]]:
    with open(path, "r", encoding="utf-8") as fh:
        tokens = fh.read().split()
    m, n, p = int(tokens[0]), int(tokens[1]), int(tokens[2])
    idx = 3
    A = []
    for _ in range(m):
        A.append([int(x) for x in tokens[idx : idx + n]])
        idx += n
    B = []
    for _ in range(n):
        B.append([int(x) for x in tokens[idx : idx + p]])
        idx += p
    return m, n, p, A, B


def _run_mapper(split_path: str, matrix_b_path: str, out_path: str) -> None:
    with open(split_path, "r", encoding="utf-8") as fin, open(
        out_path, "w", encoding="utf-8"
    ) as fout:
        subprocess.run(
            [sys.executable, str(MAPPER_SCRIPT), "--matrix-b", matrix_b_path],
            stdin=fin,
            stdout=fout,
            check=True,
        )


def run_mapreduce_matmul(
    A: List[List[int]],
    B: List[List[int]],
    num_mappers: int = 4,
) -> Tuple[List[List[int]], dict]:
    m = len(A)
    n = len(B)
    p = len(B[0])
    num_mappers = max(1, num_mappers)

    work_dir = tempfile.mkdtemp(prefix="pargrid_mr_")
    try:
        # Stage 0: Replicate Matrix B (Distributed Cache) & split A horizontally
        b_path = os.path.join(work_dir, "matrix_b.txt")
        with open(b_path, "w", encoding="utf-8") as fb:
            for row in B:
                fb.write(" ".join(map(str, row)) + "\n")

        base = m // num_mappers
        rem = m % num_mappers
        split_jobs = []
        row_idx = 0
        for mid in range(num_mappers):
            cnt = base + (1 if mid < rem else 0)
            if cnt == 0:
                continue
            sp_path = os.path.join(work_dir, f"split_{mid:03d}.tsv")
            out_path = os.path.join(work_dir, f"map_{mid:03d}.tsv")
            with open(sp_path, "w", encoding="utf-8") as fs:
                for _ in range(cnt):
                    fs.write(f"{row_idx}\t{' '.join(map(str, A[row_idx]))}\n")
                    row_idx += 1
            split_jobs.append((sp_path, b_path, out_path))

        t_total_0 = time.perf_counter()

        # Stage 1: Parallel Map Phase
        t_map_0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(split_jobs)) as ex:
            futs = [ex.submit(_run_mapper, sp, bp, op) for sp, bp, op in split_jobs]
            for f in futs:
                f.result()
        t_map = time.perf_counter() - t_map_0

        # Stage 2: Shuffle & Key-Sort Phase
        t_shuf_0 = time.perf_counter()
        lines: List[str] = []
        for _, _, op in split_jobs:
            with open(op, "r", encoding="utf-8") as fm:
                lines.extend(fm.readlines())
        lines.sort()
        shuffled_path = os.path.join(work_dir, "shuffled.tsv")
        with open(shuffled_path, "w", encoding="utf-8") as fsh:
            fsh.writelines(lines)
        t_shuf = time.perf_counter() - t_shuf_0

        # Stage 3: Reduce Phase
        t_red_0 = time.perf_counter()
        final_path = os.path.join(work_dir, "output_c.txt")
        with open(shuffled_path, "r", encoding="utf-8") as fin, open(
            final_path, "w", encoding="utf-8"
        ) as fout:
            subprocess.run(
                [sys.executable, str(REDUCER_SCRIPT)],
                stdin=fin,
                stdout=fout,
                check=True,
            )
        t_red = time.perf_counter() - t_red_0
        t_total = time.perf_counter() - t_total_0

        C: List[List[int]] = []
        with open(final_path, "r", encoding="utf-8") as fo:
            for line in fo:
                if line.strip():
                    C.append([int(x) for x in line.split()])

        metrics = {
            "algo": "matmul_mapreduce_row_row",
            "m": m,
            "n": n,
            "p": p,
            "procs": num_mappers,
            "map_s": round(t_map, 6),
            "shuffle_s": round(t_shuf, 6),
            "reduce_s": round(t_red, 6),
            "total_s": round(t_total, 6),
            "compute_s": round(t_map, 6),
            "comm_s": round(t_shuf + t_red, 6),
            "comm_pct": round(100.0 * (t_shuf + t_red) / t_total, 2) if t_total > 0 else 0.0,
            "checksum": fnv1a_64_matrix(C),
        }
        return C, metrics
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed MapReduce Row-Row MatMul Runner")
    parser.add_argument("--input", help="Input matrix file (m n p, then A, then B)")
    parser.add_argument("--gen", nargs=3, type=int, metavar=("M", "N", "P"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mappers", type=int, default=4)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--print", dest="print_out", action="store_true")
    args = parser.parse_args()

    if args.gen:
        m, n, p = args.gen
        A, B = generate_matrices_matching_cpp(m, n, p, args.seed)
    elif args.input:
        m, n, p, A, B = read_matrices_file(args.input)
    else:
        tokens = sys.stdin.read().split()
        m, n, p = int(tokens[0]), int(tokens[1]), int(tokens[2])
        idx = 3
        A = [[int(x) for x in tokens[idx + i * n : idx + (i + 1) * n]] for i in range(m)]
        idx += m * n
        B = [[int(x) for x in tokens[idx + i * p : idx + (i + 1) * p]] for i in range(n)]

    C, metrics = run_mapreduce_matmul(A, B, num_mappers=args.mappers)

    if args.bench:
        print(json.dumps(metrics))
    if args.print_out or not args.bench:
        for row in C:
            print(" ".join(map(str, row)))


if __name__ == "__main__":
    main()
