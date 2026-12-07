#!/usr/bin/env python3
"""Hadoop Streaming Mapper for Distributed Matrix Multiplication (Row-Row Method).

Data Distribution:
  - Matrix B (n x p) is replicated into local memory via Distributed Cache
    (specified via --matrix-b PATH or default ./matrix_b.txt).
  - Matrix A (m x n) is streamed row-by-row on stdin as:
        <row_idx>\t<a_0> <a_1> ... <a_{n-1}>

Map Phase:
  - For each row i of A, computes c_i = sum_{k=0}^{n-1} a_{i,k} * B[k, :]
    independently with zero inter-mapper communication.
  - Emits zero-padded row key for lexicographic Hadoop shuffle ordering:
        <row_idx:010d>\t<c_0> <c_1> ... <c_{p-1}>
"""

import argparse
import os
import sys
from typing import List


def load_matrix_b(path: str) -> List[List[int]]:
    rows: List[List[int]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append([int(x) for x in stripped.split()])
    if not rows:
        raise ValueError(f"Matrix B file '{path}' is empty.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="MapReduce Row-Row MatMul Mapper")
    parser.add_argument(
        "--matrix-b",
        default=os.environ.get("MATRIX_B_PATH", "matrix_b.txt"),
        help="Path to locally replicated Matrix B (Distributed Cache file).",
    )
    args = parser.parse_args()

    matrix_b = load_matrix_b(args.matrix_b)
    n = len(matrix_b)
    p = len(matrix_b[0])

    out = sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        row_key, vals_str = line.split("\t", 1)
        row_idx = int(row_key)
        a_row = [int(x) for x in vals_str.split()]
        if len(a_row) != n:
            raise ValueError(
                f"Dimension mismatch at row {row_idx}: A has {len(a_row)} cols, B has {n} rows."
            )

        c_row = [0] * p
        for k, aik in enumerate(a_row):
            if aik == 0:
                continue
            b_row = matrix_b[k]
            for j in range(p):
                c_row[j] += aik * b_row[j]

        out.write(f"{row_idx:010d}\t{' '.join(map(str, c_row))}\n")


if __name__ == "__main__":
    main()
