# ParGrid — Technical Performance & Scalability Report

## 1. Experimental Setup & Implementation Notes

- **Hardware**: 8 physical cores (Apple Silicon, 4 Performance + 4 Efficiency cores), 8 GB unified memory.
- **Software**: OpenMPI 5.0.11, Apple Clang C++17 (`-O3 -std=c++17 -Wall -Wextra`), Python 3.13.
- **Methodology**: Each MPI configuration runs 3 independent trials after an `MPI_Barrier` synchronization barrier; median wall-clock times (`MPI_Wtime` max across ranks) are reported. Every run validates its 64-bit FNV-1a output checksum against the sequential baseline.
- **Data Types & Partitioning**: All matrix computations use `int64_t` to prevent overflow on $1024 \times 1024$ integer inputs. Non-divisible dimensions ($m \bmod P \neq 0$, $n \bmod P \neq 0$, and $m < P$ or $n < P$) are handled cleanly using `MPI_Scatterv` / `MPI_Gatherv` with balanced remainder assignment ($\lfloor N/P \rfloor + [r < N \bmod P]$).
- **Bitonic Sort Optimization**: Each hypercube step performs an $O(k)$ linear two-pointer compare-split merge between locally sorted chunks rather than re-sorting after element-wise exchange, reducing per-step local complexity from $O(k \log k)$ to $O(k)$ while preserving exact bitonic sorting-network semantics.

---

## 2. Correctness Verification Summary

All 104 automated tests in `tests/test_pargrid.py` pass across $P \in \{1, 2, 3, 4, 8\}$ and mapper counts $M \in \{1, 2, 3, 5\}$:

- **Worked manual cases**: $3 \times 2 \cdot 2 \times 3$, uneven $4 \times 2 \cdot 2 \times 2$, and uneven $2 \times 3 \cdot 3 \times 2$ verified element-by-element.
- **Degenerate & boundary cases**: $(1,1,1)$, single row $m=1$, single inner dimension $n=1$, single column $p=1$, prime dimensions $(17, 13, 19)$, skewed tall $(64, 5, 12)$, skewed wide $(5, 64, 7)$.
- **Bitonic Sort cases**: $N=P$ (1 element/rank), $P=1$ (pure local sort), already-sorted, reverse-sorted, all-duplicates, negative values, and large random arrays up to $N = 2^{22}$ verified bit-for-bit against `std::sort`.

---

## 3. MPI Row-Row Matrix Multiplication Results

### Speedup $S(P) = T_1 / T_P$

| Input Size | $P=1$ | $P=2$ | $P=4$ | $P=8$ |
|------------|:-----:|:-----:|:-----:|:-----:|
| Small ($256 \times 256$) | 1.00 | 1.87 | 2.65 | 1.56 |
| Medium ($512 \times 512$) | 1.00 | 1.83 | 2.79 | 2.31 |
| Large ($768 \times 768$) | 1.00 | 1.89 | 2.43 | 1.95 |
| Very Large ($1024 \times 1024$) | 1.00 | 1.80 | 2.22 | 2.12 |
| Skewed Tall ($2048 \times 128 \times 512$) | 1.00 | 1.81 | 2.44 | **3.15** |
| Skewed Wide ($128 \times 2048 \times 512$) | 1.00 | 1.83 | 1.96 | 1.68 |

### Raw Runtime (seconds), Efficiency $E(P)$, and Communication Share

| Input Size | $P=1$ (s) | $P=2$ (s / $E$ / Comm%) | $P=4$ (s / $E$ / Comm%) | $P=8$ (s / $E$ / Comm%) |
|------------|:---------:|:-----------------------:|:-----------------------:|:-----------------------:|
| $256 \times 256$ | 0.0056 | 0.0030 / 0.94 / 9.1% | 0.0021 / 0.66 / 33.0% | 0.0036 / 0.20 / 80.3% |
| $512 \times 512$ | 0.0429 | 0.0235 / 0.91 / 4.2% | 0.0154 / 0.70 / 14.3% | 0.0186 / 0.29 / 60.2% |
| $768 \times 768$ | 0.1430 | 0.0758 / 0.94 / 2.0% | 0.0589 / 0.61 / 7.6% | 0.0732 / 0.24 / 29.2% |
| $1024 \times 1024$ | 0.3484 | 0.1938 / 0.90 / 1.9% | 0.1572 / 0.55 / 4.8% | 0.1642 / 0.27 / 11.3% |
| Tall ($2048 \times 128 \times 512$) | 0.0466 | 0.0257 / 0.91 / 8.5% | 0.0192 / 0.61 / 37.5% | 0.0148 / 0.39 / 45.8% |
| Wide ($128 \times 2048 \times 512$) | 0.0436 | 0.0239 / 0.91 / 6.8% | 0.0222 / 0.49 / 20.7% | 0.0259 / 0.21 / 30.7% |

---

## 4. MPI Column-Row Matrix Multiplication Results

### Speedup $S(P) = T_1 / T_P$

| Input Size | $P=1$ | $P=2$ | $P=4$ | $P=8$ |
|------------|:-----:|:-----:|:-----:|:-----:|
| Small ($256 \times 256$) | 1.00 | 1.50 | **3.17** | 1.40 |
| Medium ($512 \times 512$) | 1.00 | 1.92 | **3.34** | 2.44 |
| Large ($768 \times 768$) | 1.00 | 1.90 | 2.30 | 1.48 |
| Very Large ($1024 \times 1024$) | 1.00 | 1.87 | 1.20 | 0.97 |
| Skewed Tall ($2048 \times 128 \times 512$) | 1.00 | 1.45 | 1.13 | 1.02 |
| Skewed Wide ($128 \times 2048 \times 512$) | 1.00 | 1.94 | **3.56** | **3.46** |

### Raw Runtime (seconds), Efficiency $E(P)$, and Communication Share

| Input Size | $P=1$ (s) | $P=2$ (s / $E$ / Comm%) | $P=4$ (s / $E$ / Comm%) | $P=8$ (s / $E$ / Comm%) |
|------------|:---------:|:-----------------------:|:-----------------------:|:-----------------------:|
| $256 \times 256$ | 0.0059 | 0.0039 / 0.75 / 12.9% | 0.0018 / 0.79 / 19.5% | 0.0042 / 0.18 / 81.3% |
| $512 \times 512$ | 0.0427 | 0.0222 / 0.96 / 3.4% | 0.0128 / 0.84 / 10.1% | 0.0175 / 0.31 / 65.7% |
| $768 \times 768$ | 0.1509 | 0.0795 / 0.95 / 2.4% | 0.0656 / 0.58 / 4.6% | 0.1022 / 0.19 / 8.7% |
| $1024 \times 1024$ | 0.3556 | 0.1900 / 0.94 / 2.3% | 0.2962 / 0.30 / 2.4% | 0.3663 / 0.12 / 14.3% |
| Tall ($2048 \times 128 \times 512$) | 0.0514 | 0.0354 / 0.73 / 8.5% | 0.0454 / 0.28 / 10.5% | 0.0505 / 0.13 / 27.8% |
| Wide ($128 \times 2048 \times 512$) | 0.0439 | 0.0227 / 0.97 / 5.3% | 0.0123 / 0.89 / 9.4% | 0.0127 / 0.43 / 55.7% |

![MPI Matrix Multiplication Scaling](docs/plots/matmul_scaling.png)
![Row-Row vs Column-Row Aspect Ratio](docs/plots/row_vs_col_aspect_ratio.png)

### Key Architectural Finding: Row-Row vs. Column-Row
- **Communication Volume**: Row-Row broadcasts $B$ ($np$ words to all $P$ ranks) and gathers $C$ ($mp$ total words). Column-Row scatters $A$ ($mn$ total words) and $B$ ($np$ total words) but reduces $P$ full copies of $C$ ($P \cdot mp$ words aggregated via `MPI_Reduce`).
- **Cache Footprint**: In Column-Row on $1024 \times 1024$, each of the $P$ ranks allocates and repeatedly streams a full 8 MB partial $C$ buffer ($8P$ MB aggregate working set), exhausting the shared L2/LLC cache at $P \ge 4$ and causing memory-bandwidth saturation. In contrast, Row-Row partitions $C$ across ranks ($8/P$ MB per rank), keeping working sets cache-resident.
- **Aspect-Ratio Crossover**: When $m \gg n$ (Tall), Row-Row wins decisively (`14.8 ms` vs `50.5 ms` at $P=8$). When $n \gg m$ (Wide), Column-Row's tiny output matrix ($128 \times 512 = 512\text{ KB}$) fits cleanly in L2 cache while avoiding a $2048 \times 512$ broadcast, delivering **3.56× speedup at $P=4$ (89% efficiency)**.

---

## 5. MPI Parallel Bitonic Sort Results

### Speedup $S(P) = T_1 / T_P$

| Input Size ($N$) | $P=1$ | $P=2$ | $P=4$ | $P=8$ |
|------------------|:-----:|:-----:|:-----:|:-----:|
| Small ($2^{16} = 65\text{K}$) | 1.00 | 1.54 | 1.56 | 0.21 |
| Medium ($2^{18} = 262\text{K}$) | 1.00 | 1.66 | 2.20 | 1.51 |
| Large ($2^{20} = 1.05\text{M}$) | 1.00 | 1.71 | 2.25 | 1.64 |
| Very Large ($2^{22} = 4.19\text{M}$) | 1.00 | 1.71 | **2.46** | 1.83 |

### Raw Runtime (seconds), Efficiency $E(P)$, and Communication Share

| Input Size ($N$) | Seq (s) | $P=1$ (s) | $P=2$ (s / $E$ / Comm%) | $P=4$ (s / $E$ / Comm%) | $P=8$ (s / $E$ / Comm%) |
|------------------|:-------:|:---------:|:-----------------------:|:-----------------------:|:-----------------------:|
| $2^{16}$ | 0.0013 | 0.0014 | 0.0009 / 0.77 / 23.4% | 0.0009 / 0.39 / 52.1% | 0.0065 / 0.03 / 95.9% |
| $2^{18}$ | 0.0052 | 0.0057 | 0.0034 / 0.83 / 17.3% | 0.0026 / 0.55 / 33.8% | 0.0038 / 0.19 / 71.4% |
| $2^{20}$ | 0.0224 | 0.0244 | 0.0143 / 0.85 / 15.9% | 0.0108 / 0.56 / 31.0% | 0.0149 / 0.21 / 69.0% |
| $2^{22}$ | 0.0936 | 0.1036 | 0.0606 / 0.85 / 16.0% | 0.0420 / 0.62 / 26.8% | 0.0566 / 0.23 / 59.4% |

![MPI Bitonic Sort Scaling](docs/plots/bitonic_scaling.png)
![Communication vs Computation Breakdown](docs/plots/comm_vs_comp_breakdown.png)

### Communication vs. Computation Analysis
In Bitonic Sort, the number of `MPI_Sendrecv` exchange rounds grows quadratically with hypercube dimension: $\frac{d(d+1)}{2}$ exchanges ($1$ for $P=2$, $3$ for $P=4$, $6$ for $P=8$), each transferring $N/P$ 64-bit elements. Consequently:
- For $N = 2^{16}$, MPI synchronization dominates at $P=8$ (**95.9% communication**), causing slowdown.
- As $N$ scales to $2^{22}$ (4.19M integers, 33.5 MB), local sorting computation amortizes communication, reducing communication share at $P=4$ to **26.8%** and delivering **2.46× speedup** (`42.0 ms` vs `103.6 ms`).
- Moving from $P=4 \to 8$ doubles the exchange rounds ($3 \to 6$) while also spilling from the 4 Performance cores onto the 4 lower-clock Efficiency cores, explaining the inflection at $P=8$ on heterogeneous desktop silicon.

---

## 6. MPI vs. MapReduce (Row-Row Matrix Multiplication)

| Matrix Size | Workers ($P=M$) | MPI Row-Row (s) | MapReduce Total (s) | MR Map (s) | MR Shuffle (s) | MR Reduce (s) | Speed Ratio |
|-------------|:---------------:|:---------------:|:-------------------:|:----------:|:--------------:|:-------------:|:-----------:|
| $64 \times 64$ | 4 | 0.00008 | 0.0655 | 0.0383 | 0.0005 | 0.0268 | ~800× |
| $128 \times 128$ | 4 | 0.00048 | 0.0924 | 0.0625 | 0.0007 | 0.0292 | ~192× |
| $256 \times 256$ | 4 | 0.00195 | 0.2944 | 0.2563 | 0.0019 | 0.0362 | ~151× |
| $384 \times 384$ | 1 | 0.01823 | 3.0426 | 2.9905 | 0.0020 | 0.0502 | ~167× |
| $384 \times 384$ | 2 | 0.00953 | 1.6165 | 1.5634 | 0.0035 | 0.0496 | ~170× |
| $384 \times 384$ | 4 | 0.00545 | 0.9070 | 0.8567 | 0.0020 | 0.0484 | ~166× |
| $384 \times 384$ | 8 | 0.00855 | 0.7902 | 0.7360 | 0.0035 | 0.0507 | ~92× |

![MPI vs MapReduce MatMul](docs/plots/mpi_vs_mapreduce_matmul.png)

### Observations
- **MapReduce Parallel Scaling**: At $384 \times 384$, MapReduce scales smoothly from `3.04s` ($M=1$) to `0.79s` ($M=8$, **3.85× speedup**) because the Map phase dominates (~93% of runtime) and rows are completely independent once $B$ is replicated via Distributed Cache.
- **Paradigm Trade-off**: MPI operates directly on binary in-memory arrays with sub-millisecond collective IPC (`5.45 ms` at $384 \times 384$), whereas MapReduce incurs subprocess startup, ASCII text serialization/deserialization, and disk-backed shuffle/sort barriers — trading raw speed for automatic fault tolerance, elastic data-local scheduling, and out-of-core scalability across commodity clusters.

---

## 7. Conclusions

1. **Algorithm selection must follow matrix geometry**: Row-Row excels on tall/square matrices with large output footprints; Column-Row excels on wide inner-dimension products ($n \gg m$).
2. **Granularity governs parallel efficiency**: Both MPI Bitonic Sort and Matrix Multiplication require sufficient per-rank work ($N \ge 2^{20}$, $m,n,p \ge 512$) to amortize collective synchronization overhead.
3. **MPI vs. MapReduce occupy distinct operational regimes**: MPI is ideal for tightly-coupled in-memory HPC linear algebra, while MapReduce provides simple, fault-tolerant horizontal scaling when datasets live in distributed storage (HDFS) and exceed aggregate RAM.
