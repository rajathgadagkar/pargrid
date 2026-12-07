#include "../common/matrix_io.hpp"

#include <mpi.h>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

/**
 * Distributed Matrix Multiplication — MPI Row-Row Method
 *
 * Partitioning:
 *   - Matrix A (m x n) is partitioned horizontally across P ranks via MPI_Scatterv.
 *     Rank r receives (m / P) + (r < (m % P) ? 1 : 0) rows.
 *   - Matrix B (n x p) is broadcast in full to all ranks via MPI_Bcast.
 * Computation:
 *   - Each rank computes its assigned row-slice of C independently:
 *       c_i = sum_{k=0}^{n-1} a_i[k] * B[k, :]
 * Collection:
 *   - Root gathers all row-slices via MPI_Gatherv to reconstruct C (m x p).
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
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();
    double t_comm = 0.0;

    // Broadcast matrix dimensions
    double tc0 = MPI_Wtime();
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
    m = dims[0];
    n = dims[1];
    p = dims[2];

    // Broadcast matrix B (n x p) in full to all ranks
    std::vector<int64_t> B;
    if (rank == 0) {
        B = std::move(prob.B);
    } else {
        B.resize(static_cast<size_t>(n) * p);
    }
    MPI_Bcast(B.data(), static_cast<int>(static_cast<size_t>(n) * p),
              MPI_INT64_T, 0, MPI_COMM_WORLD);

    // Compute horizontal row distribution for A (handles m not divisible by P and m < P)
    std::vector<int> row_counts(size), row_displs(size);
    std::vector<int> send_counts_A(size), send_displs_A(size);
    std::vector<int> recv_counts_C(size), recv_displs_C(size);
    int base_rows = m / size;
    int rem_rows = m % size;
    int offset = 0;
    for (int r = 0; r < size; ++r) {
        row_counts[r] = base_rows + (r < rem_rows ? 1 : 0);
        row_displs[r] = offset;
        send_counts_A[r] = row_counts[r] * n;
        send_displs_A[r] = offset * n;
        recv_counts_C[r] = row_counts[r] * p;
        recv_displs_C[r] = offset * p;
        offset += row_counts[r];
    }

    int local_rows = row_counts[rank];
    std::vector<int64_t> local_A(static_cast<size_t>(local_rows) * n);
    MPI_Scatterv(rank == 0 ? prob.A.data() : nullptr,
                 send_counts_A.data(), send_displs_A.data(), MPI_INT64_T,
                 local_A.data(), send_counts_A[rank], MPI_INT64_T,
                 0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Local Row-Row Computation: c_i = sum_k a_i[k] * B[k, :]
    double t_comp_start = MPI_Wtime();
    std::vector<int64_t> local_C(static_cast<size_t>(local_rows) * p, 0);
    for (int i = 0; i < local_rows; ++i) {
        int64_t *c_row = &local_C[static_cast<size_t>(i) * p];
        const int64_t *a_row = &local_A[static_cast<size_t>(i) * n];
        for (int k = 0; k < n; ++k) {
            const int64_t aik = a_row[k];
            if (aik == 0) continue;
            const int64_t *b_row = &B[static_cast<size_t>(k) * p];
            for (int j = 0; j < p; ++j) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    double t_comp = MPI_Wtime() - t_comp_start;

    // Gather row-slices of C at root
    tc0 = MPI_Wtime();
    std::vector<int64_t> C;
    if (rank == 0) {
        C.resize(static_cast<size_t>(m) * p);
    }
    MPI_Gatherv(local_C.data(), recv_counts_C[rank], MPI_INT64_T,
                rank == 0 ? C.data() : nullptr,
                recv_counts_C.data(), recv_displs_C.data(), MPI_INT64_T,
                0, MPI_COMM_WORLD);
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
                      << "{\"algo\":\"matmul_mpi_row_row\",\"m\":" << m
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
