#!/usr/bin/env python3
"""Hadoop Streaming Reducer for Distributed Matrix Multiplication (Row-Row Method).

Reduce Phase:
  - Receives shuffled & key-sorted intermediate pairs from the MapReduce framework:
        <row_idx:010d>\t<c_0> <c_1> ... <c_{p-1}>
  - Validates uniqueness/aggregation per row key and emits final reconstructed
    rows of Matrix C in ascending row order.
"""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="MapReduce Row-Row MatMul Reducer")
    parser.add_argument(
        "--keep-key",
        action="store_true",
        help="Emit '<row_idx>\\t<values>' instead of plain matrix rows.",
    )
    args = parser.parse_args()

    current_key = None
    acc_row = None
    out = sys.stdout

    def flush() -> None:
        if current_key is None or acc_row is None:
            return
        vals = " ".join(map(str, acc_row))
        if args.keep_key:
            out.write(f"{current_key}\t{vals}\n")
        else:
            out.write(f"{vals}\n")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        key, vals_str = line.split("\t", 1)
        vals = [int(x) for x in vals_str.split()]
        if key == current_key:
            for j, v in enumerate(vals):
                acc_row[j] += v
        else:
            flush()
            current_key = key
            acc_row = vals

    flush()


if __name__ == "__main__":
    main()
