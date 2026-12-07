"""Comprehensive correctness test suite for ParGrid.

Verifies:
  - MPI Row-Row Matrix Multiplication (even/uneven m, m < P, skewed tall/wide, m=1, n=1, p=1)
  - MPI Column-Row Matrix Multiplication (even/uneven n, n < P, skewed tall/wide, m=1, n=1, p=1)
  - MapReduce Row-Row Matrix Multiplication (even/uneven splits, skewed, edge cases)
  - MPI Bitonic Sort (P=1, 2, 4, 8; N=P edge case; duplicates; negatives; sorted/reverse; large N)
  - Exact bit-for-bit agreement with sequential reference implementations.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
MR_RUNNER = ROOT / "src" / "mapreduce" / "run_mapreduce.py"


def run_mpi(binary: str, np: int, args=None, stdin_text: str = None) -> subprocess.CompletedProcess:
    cmd = ["mpirun", "--oversubscribe", "-np", str(np), str(BUILD / binary)]
    if args:
        cmd.extend(args)
    return subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=True,
    )


def run_seq(binary: str, args=None, stdin_text: str = None) -> subprocess.CompletedProcess:
    cmd = [str(BUILD / binary)]
    if args:
        cmd.extend(args)
    return subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=True,
    )


def parse_matrix(text: str):
    return [[int(x) for x in line.split()] for line in text.strip().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Matrix Multiplication — Exact Worked Examples
# ---------------------------------------------------------------------------

EXAMPLE_1_INPUT = """3 2 3
1 2
0 3
-1 4
2 3 4
1 0 -1
"""
EXAMPLE_1_EXPECTED = [
    [4, 3, 2],
    [3, 0, -3],
    [2, -3, -8],
]

EXAMPLE_2_INPUT = """4 2 2
1 0
2 -1
0 3
1 1
1 2
0 1
"""
EXAMPLE_2_EXPECTED = [
    [1, 2],
    [2, 3],
    [0, 3],
    [1, 3],
]

EXAMPLE_3_INPUT = """2 3 2
1 0 2
3 1 0
1 2
0 1
2 0
"""
EXAMPLE_3_EXPECTED = [
    [5, 2],
    [3, 7],
]


@pytest.mark.parametrize(
    "inp,expected",
    [
        (EXAMPLE_1_INPUT, EXAMPLE_1_EXPECTED),
        (EXAMPLE_2_INPUT, EXAMPLE_2_EXPECTED),
        (EXAMPLE_3_INPUT, EXAMPLE_3_EXPECTED),
    ],
)
@pytest.mark.parametrize("np", [1, 2, 3, 4, 8])
def test_mpi_matmul_worked_examples(inp, expected, np):
    res_rr = run_mpi("matmul_row_row", np, stdin_text=inp)
    assert parse_matrix(res_rr.stdout) == expected

    res_cr = run_mpi("matmul_col_row", np, stdin_text=inp)
    assert parse_matrix(res_cr.stdout) == expected


@pytest.mark.parametrize(
    "inp,expected",
    [
        (EXAMPLE_1_INPUT, EXAMPLE_1_EXPECTED),
        (EXAMPLE_2_INPUT, EXAMPLE_2_EXPECTED),
        (EXAMPLE_3_INPUT, EXAMPLE_3_EXPECTED),
    ],
)
@pytest.mark.parametrize("mappers", [1, 2, 3, 5])
def test_mapreduce_matmul_worked_examples(inp, expected, mappers):
    res = subprocess.run(
        [sys.executable, str(MR_RUNNER), "--mappers", str(mappers)],
        input=inp,
        text=True,
        capture_output=True,
        check=True,
    )
    assert parse_matrix(res.stdout) == expected


@pytest.mark.parametrize(
    "m,n,p",
    [
        (1, 1, 1),       # minimal edge case
        (1, 7, 5),       # single row (m=1)
        (7, 1, 5),       # single inner dim (n=1)
        (5, 7, 1),       # single col (p=1)
        (64, 5, 12),     # skewed tall (m >> n)
        (5, 64, 7),      # skewed wide (n >> m)
        (17, 13, 19),    # prime dimensions (indivisible by 2, 4, 8)
        (64, 64, 64),    # even square
        (75, 53, 61),    # uneven rectangular
    ],
)
@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_mpi_matmul_shapes_against_sequential(m, n, p, np):
    seq = json.loads(run_seq("matmul_seq", ["--gen", str(m), str(n), str(p), "--seed", "123", "--bench"]).stdout)
    rr = json.loads(run_mpi("matmul_row_row", np, ["--gen", str(m), str(n), str(p), "--seed", "123", "--bench"]).stdout)
    cr = json.loads(run_mpi("matmul_col_row", np, ["--gen", str(m), str(n), str(p), "--seed", "123", "--bench"]).stdout)

    assert rr["checksum"] == seq["checksum"], f"Row-Row mismatch for {(m,n,p)} P={np}"
    assert cr["checksum"] == seq["checksum"], f"Col-Row mismatch for {(m,n,p)} P={np}"


def test_mapreduce_matmul_skewed_and_edge_cases():
    shapes = [(1, 1, 1), (1, 10, 4), (10, 1, 4), (35, 6, 8), (6, 35, 8), (19, 17, 23)]
    for m, n, p in shapes:
        # Write matrix file so sequential C++ and MapReduce Python read identical input
        import random
        rng = random.Random(99 + m + n + p)
        lines = [f"{m} {n} {p}"]
        for _ in range(m):
            lines.append(" ".join(str(rng.randint(-10, 10)) for _ in range(n)))
        for _ in range(n):
            lines.append(" ".join(str(rng.randint(-10, 10)) for _ in range(p)))
        data = "\n".join(lines) + "\n"

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(data)
            tpath = tf.name
        try:
            seq_out = parse_matrix(run_seq("matmul_seq", ["--input", tpath, "--print"]).stdout)
            mr_out = parse_matrix(
                subprocess.run(
                    [sys.executable, str(MR_RUNNER), "--input", tpath, "--mappers", "3"],
                    text=True,
                    capture_output=True,
                    check=True,
                ).stdout
            )
            assert mr_out == seq_out, f"MapReduce mismatch for shape {(m, n, p)}"
        finally:
            os.unlink(tpath)


# ---------------------------------------------------------------------------
# Bitonic Sort — Worked Examples, Edge Cases, Large Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "arr",
    [
        [4, 1, 3, 2],
        [5, 3, 8, 1, 9, 2, 7, 4],
        [10, 9, 8, 7, 6, 5, 4, 3],           # reverse sorted
        [1, 2, 3, 4, 5, 6, 7, 8],            # already sorted
        [5, 5, 5, 5, 5, 5, 5, 5],            # all duplicates
        [-100, 42, 0, -1, 999, -999, 42, 0], # negatives & ties
    ],
)
@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_mpi_bitonic_small_and_edge_cases(arr, np):
    if len(arr) < np:
        pytest.skip("N < P not applicable")
    inp = f"{len(arr)}\n" + " ".join(map(str, arr)) + "\n"
    res = run_mpi("bitonic_sort", np, stdin_text=inp)
    got = [int(x) for x in res.stdout.strip().split()]
    assert got == sorted(arr)


@pytest.mark.parametrize("N", [8, 64, 1024, 65536])
@pytest.mark.parametrize("np", [1, 2, 4, 8])
def test_mpi_bitonic_random_against_sequential(N, np):
    seq = json.loads(run_seq("bitonic_seq", ["--gen", str(N), "--seed", "777", "--bench"]).stdout)
    par = json.loads(run_mpi("bitonic_sort", np, ["--gen", str(N), "--seed", "777", "--bench"]).stdout)
    assert par["checksum"] == seq["checksum"], f"Bitonic sort mismatch for N={N}, P={np}"
