# ParGrid — Distributed Matrix & Sorting Engine (MPI & MapReduce)

[![ParGrid CI](https://github.com/rajathgadagkar/pargrid/actions/workflows/ci.yml/badge.svg)](https://github.com/rajathgadagkar/pargrid/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)
![OpenMPI](https://img.shields.io/badge/MPI-OpenMPI%205-orange.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**ParGrid** is a high-performance distributed numerical computing and parallel sorting engine implementing classic data-parallel decomposition strategies across **MPI (C++17)** and **MapReduce (Hadoop Streaming / multi-process)**. It provides exact sequential reference baselines, automated bit-for-bit checksum verification, SLURM/Hadoop deployment launchers, and an empirical benchmarking suite analyzing strong scaling, parallel efficiency, aspect-ratio sensitivity, and communication-to-computation trade-offs.

---

## Implemented Algorithms

| Algorithm | Paradigm | Communication Pattern | Key Properties |
|---|---|---|---|
| **Row-Row Matrix Multiplication** | MPI (`C++17`) | `MPI_Bcast(B)` + `MPI_Scatterv(A)` + `MPI_Gatherv(C)` | Cache-friendly `i-k-j` SAXPY loop; handles indivisible $m \bmod P \neq 0$ and $m < P$; optimal for tall matrices ($m \gg n$). |
| **Column-Row Matrix Multiplication** | MPI (`C++17`) | `MPI_Scatterv(Aᵀ)` + `MPI_Scatterv(B)` + `MPI_Reduce(C, MPI_SUM)` | Zero full-matrix broadcast; rank-1 outer products summed via reduction; optimal for wide inner dimensions ($n \gg m$). |
| **Row-Row Matrix Multiplication** | MapReduce (`Hadoop Streaming`) | Distributed Cache (`B`) + Parallel Map Splits + Shuffle/Sort + Reduce | Zero-padded row keys guarantee deterministic ordering; supports Apache Hadoop Streaming and local multi-process execution. |
| **Parallel Bitonic Sort** | MPI (`C++17`) | `MPI_Scatter` + Hypercube `MPI_Sendrecv` + `MPI_Gather` | $O(k)$ linear compare-split merge per butterfly step across $d = \log_2 P$ hypercube stages; handles $P=1$ and $N=P$. |

---

## System Architecture

```mermaid
flowchart LR
    subgraph MPI_RR["MPI Row-Row MatMul"]
        R0[Root: A, B] -->|MPI_Bcast B| W1[Rank 0..P-1]
        R0 -->|MPI_Scatterv rows of A| W1
        W1 -->|Local SAXPY c_i = Σ a_ik B_k| W1
        W1 -->|MPI_Gatherv rows of C| R1[Root: C]
    end

    subgraph MPI_CR["MPI Column-Row MatMul"]
        R2[Root: A_col, B_row] -->|MPI_Scatterv cols A & rows B| W2[Rank 0..P-1]
        W2 -->|Rank-1 Outer Products Σ A_k B_k| W2
        W2 -->|MPI_Reduce MPI_SUM| R3[Root: C]
    end

    subgraph MR_RR["MapReduce Row-Row MatMul"]
        DC[Distributed Cache: B] -.-> M1[Mappers 1..M]
        HDFS[Split Rows of A] --> M1
        M1 -->|Key: 0000i, Val: c_i| SH[Shuffle & Sort]
        SH --> RED[Reducer]
        RED --> OUT[Reconstructed C]
    end
```

---

## Quick Start

### Prerequisites
- C++17 compiler (`g++` or `clang++`) and OpenMPI (`mpicxx`, `mpirun`)
- Python 3.11+ with `numpy`, `matplotlib`, `pytest` (`pip install -r requirements.txt`)

### Build
```bash
make all
```
Compiles all sequential baselines (`build/matmul_seq`, `build/bitonic_seq`) and MPI executables (`build/matmul_row_row`, `build/matmul_col_row`, `build/bitonic_sort`) with `-O3 -std=c++17`.

### Run Examples

```bash
# MPI Row-Row Matrix Multiplication (4 processes, 1024x1024)
mpirun -np 4 ./build/matmul_row_row --gen 1024 1024 1024 --seed 42 --bench

# MPI Column-Row Matrix Multiplication from stdin
printf "3 2 3\n1 2\n0 3\n-1 4\n2 3 4\n1 0 -1\n" | mpirun -np 3 ./build/matmul_col_row

# MapReduce Row-Row Matrix Multiplication (4 parallel mappers)
python3 src/mapreduce/run_mapreduce.py --gen 256 256 256 --mappers 4 --bench

# MPI Parallel Bitonic Sort (4 processes, N = 2^20 = 1,048,576 integers)
mpirun -np 4 ./build/bitonic_sort --gen 1048576 --seed 42 --bench
```

### Hadoop Streaming & SLURM Execution
```bash
# Apache Hadoop 3.3.6 Streaming
bash scripts/run_hadoop_matmul.sh /input/matrix_a.tsv local/matrix_b.txt /output/matrix_c

# Multi-node HPC cluster (SLURM)
sbatch scripts/slurm_benchmark.sh
```

---

## Verification & Testing

ParGrid includes **104 automated correctness tests** verifying all worked examples, skewed aspect ratios ($m \gg n$, $n \gg m$), prime/indivisible dimensions, degenerate edge cases ($m=1$, $n=1$, $p=1$, $N=P$, $P=1$), duplicates, negative values, and 64-bit FNV-1a checksum parity against sequential baselines:

```bash
pytest -v tests/
```

---

## Performance Highlights

Benchmarked on an 8-core Apple Silicon workstation (OpenMPI 5.0.11, `-O3`, median of 3 runs):

### Aspect-Ratio Sensitivity: Row-Row vs. Column-Row
![Row-Row vs Column-Row Aspect Ratio](docs/plots/row_vs_col_aspect_ratio.png)

- **Tall Matrices (`2048×128 × 128×512`)**: Row-Row achieves **3.15× speedup at P=8** (`14.8 ms`) because matrix $B$ is small while $C$ is gathered without reduction. Column-Row stalls at **1.02×** due to reducing full $2048 \times 512$ partial matrices.
- **Wide Matrices (`128×2048 × 2048×512`)**: Column-Row achieves **3.56× speedup at P=4** (`12.3 ms`, **89.0% efficiency**) by scattering both $A$ and $B$ and reducing a tiny $128 \times 512$ result, outperforming Row-Row by **1.8×**.

### MPI Scaling & Communication Breakdown
![MPI MatMul Scaling](docs/plots/matmul_scaling.png)
![Communication vs Computation Breakdown](docs/plots/comm_vs_comp_breakdown.png)

### MPI Bitonic Sort & MPI vs. MapReduce
![Bitonic Sort Scaling](docs/plots/bitonic_scaling.png)
![MPI vs MapReduce MatMul](docs/plots/mpi_vs_mapreduce_matmul.png)

See [REPORT.md](REPORT.md) for full runtime/speedup/efficiency tables, communication overhead analysis, and architectural conclusions.

---

## Reproducing Benchmarks & Plots

```bash
python3 benchmarks/run_benchmarks.py --procs 1 2 4 8 --repeats 3
python3 benchmarks/plot_results.py
```

---

## Repository Structure

```text
pargrid/
├── src/
│   ├── common/matrix_io.hpp        # Shared I/O, deterministic RNG, 64-bit FNV-1a checksum
│   ├── seq/                        # Sequential C++17 reference baselines
│   ├── mpi/                        # MPI Row-Row, Column-Row, and Bitonic Sort
│   └── mapreduce/                  # Hadoop Streaming Mapper, Reducer & multi-process runner
├── scripts/                        # Hadoop Streaming & SLURM launch scripts
├── tests/test_pargrid.py           # 104 pytest correctness & edge-case tests
├── benchmarks/                     # Benchmark harness, CSV results, and plotting scripts
├── docs/plots/                     # High-DPI empirical performance plots
├── REPORT.md                       # Detailed performance & scalability analysis report
└── Makefile
```

## License

MIT License — see [LICENSE](LICENSE).
