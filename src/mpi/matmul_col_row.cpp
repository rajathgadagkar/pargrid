#include "../common/matrix_io.hpp"

#include <mpi.h>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

/**
 * Distributed Matrix Multiplication — MPI Column-Row (Outer Product) Method
 *
 * Partitioning:
 *   - No full matrix is broadcast!
 *   - Matrix A (m x n) is packed column-major (as A^T, n x m) on root and
 *     partitioned column-wise across P ranks via MPI_Scatterv.
 *   - Matrix B (n x p) is partitioned row-wise correspondingly via MPI_Scatterv.
 *   - Rank r receives k_r = (n / P) + (r < (n % P) ? 1 : 0) column-row pairs.
 * Computation:
 *   - Each rank computes rank-1 outer products A[:, k] * B[k, :] for its assigned
 *     pairs and accumulates them into a local partial m x p matrix.
 * Collection:
 *   - Root reduces (sums) all partial m x p matrices via MPI_Reduce(..., MPI_SUM).
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    bool gen_mode = false;
    bool bench_mode = false;
    bool print_out = true;
    int m = 0, n = 0, p = 0;
    uint64_t seed = 42;
    std::string input_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gen" && i + 3 < argc) {
            gen_mode = true;
            m = std::stoi(argv[++i]);
            n = std::stoi(argv[++i]);
            p = std::stoi(argv[++i]);
            print_out = false;
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg == "--input" && i + 1 < argc) {
            input_file = argv[++i];
        } else if (arg == "--print") {
            print_out = true;
        } else if (arg == "--no-print") {
            print_out = false;
        } else if (arg == "--bench") {
            bench_mode = true;
            print_out = false;
        }
    }

    pargrid::MatrixProblem prob;
    int dims[3] = {0, 0, 0};
    std::vector<int64_t> A_colpacked; // n x m (each column of A stored contiguously)

    if (rank == 0) {
        if (gen_mode) {
            prob = pargrid::generate_matrices(m, n, p, seed);
        } else if (!input_file.empty()) {
            prob = pargrid::read_matrices_file(input_file);
        } else {
            prob = pargrid::read_matrices_stream(std::cin);
        }
        dims[0] = prob.m;
        dims[1] = prob.n;
        dims[2] = prob.p;

        // Pack columns of A contiguously for zero-strided Scatterv
        A_colpacked.resize(static_cast<size_t>(prob.n) * prob.m);
        for (int i = 0; i < prob.m; ++i) {
            const int64_t *a_row = &prob.A[static_cast<size_t>(i) * prob.n];
            for (int k = 0; k < prob.n; ++k) {
                A_colpacked[static_cast<size_t>(k) * prob.m + i] = a_row[k];
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();
    double t_comm = 0.0;

    // Broadcast dimensions
    double tc0 = MPI_Wtime();
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
    m = dims[0];
    n = dims[1];
    p = dims[2];

    // Partition the n column-row pairs across P ranks (handles n % P != 0 and n < P)
    std::vector<int> pair_counts(size);
    std::vector<int> send_counts_A(size), send_displs_A(size);
    std::vector<int> send_counts_B(size), send_displs_B(size);
    int base_pairs = n / size;
    int rem_pairs = n % size;
    int offset = 0;
    for (int r = 0; r < size; ++r) {
        pair_counts[r] = base_pairs + (r < rem_pairs ? 1 : 0);
        send_counts_A[r] = pair_counts[r] * m;
        send_displs_A[r] = offset * m;
        send_counts_B[r] = pair_counts[r] * p;
        send_displs_B[r] = offset * p;
        offset += pair_counts[r];
    }

    int local_k = pair_counts[rank];
    std::vector<int64_t> local_A_cols(static_cast<size_t>(local_k) * m);
    std::vector<int64_t> local_B_rows(static_cast<size_t>(local_k) * p);

    MPI_Scatterv(rank == 0 ? A_colpacked.data() : nullptr,
                 send_counts_A.data(), send_displs_A.data(), MPI_INT64_T,
                 local_A_cols.data(), send_counts_A[rank], MPI_INT64_T,
                 0, MPI_COMM_WORLD);

    MPI_Scatterv(rank == 0 ? prob.B.data() : nullptr,
                 send_counts_B.data(), send_displs_B.data(), MPI_INT64_T,
                 local_B_rows.data(), send_counts_B[rank], MPI_INT64_T,
                 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Local Outer-Product Accumulation: partial_C += sum_{k} A[:, k] * B[k, :]
    double t_comp_start = MPI_Wtime();
    std::vector<int64_t> partial_C(static_cast<size_t>(m) * p, 0);
    for (int k = 0; k < local_k; ++k) {
        const int64_t *a_col = &local_A_cols[static_cast<size_t>(k) * m];
        const int64_t *b_row = &local_B_rows[static_cast<size_t>(k) * p];
        for (int i = 0; i < m; ++i) {
            const int64_t aik = a_col[i];
            if (aik == 0) continue;
            int64_t *c_row = &partial_C[static_cast<size_t>(i) * p];
            for (int j = 0; j < p; ++j) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    double t_comp = MPI_Wtime() - t_comp_start;

    // Reduce (sum) all partial m x p matrices onto root via MPI_SUM
    tc0 = MPI_Wtime();
    std::vector<int64_t> C;
    if (rank == 0) {
        C.resize(static_cast<size_t>(m) * p, 0);
    }
    MPI_Reduce(partial_C.data(), rank == 0 ? C.data() : nullptr,
               static_cast<int>(static_cast<size_t>(m) * p),
               MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    double t_total = MPI_Wtime() - t_total_start;

    double max_total = 0.0, max_comp = 0.0, max_comm = 0.0;
    MPI_Reduce(&t_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (print_out) {
            pargrid::print_matrix(C, m, p);
        }
        if (bench_mode) {
            double comm_pct = (max_total > 0.0) ? (100.0 * max_comm / max_total) : 0.0;
            uint64_t csum = pargrid::matrix_checksum(C);
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"algo\":\"matmul_mpi_col_row\",\"m\":" << m
                      << ",\"n\":" << n << ",\"p\":" << p
                      << ",\"procs\":" << size
                      << ",\"total_s\":" << max_total
                      << ",\"compute_s\":" << max_comp
                      << ",\"comm_s\":" << max_comm
                      << ",\"comm_pct\":" << std::setprecision(2) << comm_pct
                      << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
        }
    }

    MPI_Finalize();
    return 0;
}
