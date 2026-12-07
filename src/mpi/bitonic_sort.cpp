#include "../common/matrix_io.hpp"

#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Merge two ascending sorted arrays of length k and keep the k smallest elements.
inline void compare_split_low(const std::vector<int64_t> &local,
                              const std::vector<int64_t> &remote,
                              std::vector<int64_t> &out) {
    const size_t k = local.size();
    size_t i = 0, j = 0, idx = 0;
    while (idx < k) {
        if (local[i] <= remote[j]) {
            out[idx++] = local[i++];
        } else {
            out[idx++] = remote[j++];
        }
    }
}

// Merge two ascending sorted arrays of length k and keep the k largest elements (in ascending order).
inline void compare_split_high(const std::vector<int64_t> &local,
                               const std::vector<int64_t> &remote,
                               std::vector<int64_t> &out) {
    const size_t k = local.size();
    size_t i = k, j = k, idx = k;
    while (idx > 0) {
        if (local[i - 1] >= remote[j - 1]) {
            out[--idx] = local[--i];
        } else {
            out[--idx] = remote[--j];
        }
    }
}

} // namespace

/**
 * Distributed Bitonic Sort — MPI Hypercube Compare-Split Implementation
 *
 * Requirements:
 *   - N and P must both be powers of 2, with N >= P (N divisible by P).
 *   - Handles edge cases N = P (1 element per rank) and P = 1 (purely local sort).
 * Algorithm:
 *   1. Scatter N/P elements to each rank.
 *   2. Locally sort each rank's chunk in ascending order.
 *   3. Execute d = log2(P) bitonic merge stages over hypercube dimensions:
 *      For stage i = 0..d-1:
 *        For step j = i down to 0:
 *          partner = rank ^ (1 << j)
 *          Exchange chunks via MPI_Sendrecv
 *          Keep lower or upper k elements via O(k) linear merge-split
 *            preserving sorted order at every rank.
 *   4. Gather sorted chunks at rank 0 via MPI_Gather.
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (!pargrid::is_power_of_two(static_cast<size_t>(size))) {
        if (rank == 0) {
            std::cerr << "Error: Number of MPI processes P=" << size
                      << " must be a power of 2.\n";
        }
        MPI_Finalize();
        return 1;
    }

    bool gen_mode = false;
    bool bench_mode = false;
    bool print_out = true;
    size_t N = 0;
    uint64_t seed = 42;
    std::string input_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gen" && i + 1 < argc) {
            gen_mode = true;
            N = std::stoull(argv[++i]);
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

    std::vector<int64_t> global_data;
    uint64_t n_bcast = 0;

    if (rank == 0) {
        if (gen_mode) {
            global_data = pargrid::generate_sequence(N, seed);
        } else if (!input_file.empty()) {
            global_data = pargrid::read_sequence_file(input_file);
        } else {
            global_data = pargrid::read_sequence_stream(std::cin);
        }
        n_bcast = global_data.size();
        if (!pargrid::is_power_of_two(n_bcast) || n_bcast < static_cast<uint64_t>(size)) {
            std::cerr << "Error: Sequence length N=" << n_bcast
                      << " must be a power of 2 and >= P=" << size << ".\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();
    double t_comm = 0.0;
    double t_comp = 0.0;

    // Broadcast N and scatter chunks
    double tc0 = MPI_Wtime();
    MPI_Bcast(&n_bcast, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    size_t local_n = static_cast<size_t>(n_bcast) / static_cast<size_t>(size);
    std::vector<int64_t> local(local_n);
    std::vector<int64_t> remote(local_n);
    std::vector<int64_t> merged(local_n);

    MPI_Scatter(rank == 0 ? global_data.data() : nullptr,
                static_cast<int>(local_n), MPI_INT64_T,
                local.data(), static_cast<int>(local_n), MPI_INT64_T,
                0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    // Step 1: Local ascending sort
    double tcomp0 = MPI_Wtime();
    std::sort(local.begin(), local.end());
    t_comp += (MPI_Wtime() - tcomp0);

    // Compute hypercube dimension d = log2(P)
    int d = 0;
    for (int tmp = size; tmp > 1; tmp >>= 1) ++d;

    // Step 2: Bitonic sorting network across hypercube stages
    for (int i = 0; i < d; ++i) {
        const bool ascending = ((rank & (1 << (i + 1))) == 0);
        for (int j = i; j >= 0; --j) {
            const int partner = rank ^ (1 << j);
            const bool keep_low = (rank < partner) ? ascending : !ascending;

            tc0 = MPI_Wtime();
            MPI_Sendrecv(local.data(), static_cast<int>(local_n), MPI_INT64_T,
                         partner, (i << 8) | j,
                         remote.data(), static_cast<int>(local_n), MPI_INT64_T,
                         partner, (i << 8) | j,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            t_comm += (MPI_Wtime() - tc0);

            tcomp0 = MPI_Wtime();
            if (keep_low) {
                compare_split_low(local, remote, merged);
            } else {
                compare_split_high(local, remote, merged);
            }
            local.swap(merged);
            t_comp += (MPI_Wtime() - tcomp0);
        }
    }

    // Step 3: Gather sorted chunks at root
    tc0 = MPI_Wtime();
    MPI_Gather(local.data(), static_cast<int>(local_n), MPI_INT64_T,
               rank == 0 ? global_data.data() : nullptr,
               static_cast<int>(local_n), MPI_INT64_T,
               0, MPI_COMM_WORLD);
    t_comm += (MPI_Wtime() - tc0);

    double t_total = MPI_Wtime() - t_total_start;

    double max_total = 0.0, max_comp = 0.0, max_comm = 0.0;
    MPI_Reduce(&t_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (print_out) {
            for (size_t i = 0; i < global_data.size(); ++i) {
                if (i > 0) std::cout << ' ';
                std::cout << global_data[i];
            }
            std::cout << '\n';
        }
        if (bench_mode) {
            double comm_pct = (max_total > 0.0) ? (100.0 * max_comm / max_total) : 0.0;
            uint64_t csum = pargrid::matrix_checksum(global_data);
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"algo\":\"bitonic_mpi\",\"N\":" << global_data.size()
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
