#include "../common/matrix_io.hpp"

#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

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
        } else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: matmul_seq [--input FILE | --gen M N P] "
                         "[--seed S] [--print|--no-print] [--bench]\n";
            return 0;
        }
    }

    pargrid::MatrixProblem prob;
    if (gen_mode) {
        prob = pargrid::generate_matrices(m, n, p, seed);
    } else if (!input_file.empty()) {
        prob = pargrid::read_matrices_file(input_file);
    } else {
        prob = pargrid::read_matrices_stream(std::cin);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> C(static_cast<size_t>(prob.m) * prob.p, 0);

    // Row-row (i-k-j) loop order for optimal spatial cache locality
    for (int i = 0; i < prob.m; ++i) {
        int64_t *c_row = &C[static_cast<size_t>(i) * prob.p];
        const int64_t *a_row = &prob.A[static_cast<size_t>(i) * prob.n];
        for (int k = 0; k < prob.n; ++k) {
            const int64_t aik = a_row[k];
            if (aik == 0) continue;
            const int64_t *b_row = &prob.B[static_cast<size_t>(k) * prob.p];
            for (int j = 0; j < prob.p; ++j) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (print_out) {
        pargrid::print_matrix(C, prob.m, prob.p);
    }
    if (bench_mode) {
        uint64_t csum = pargrid::matrix_checksum(C);
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"algo\":\"matmul_seq\",\"m\":" << prob.m
                  << ",\"n\":" << prob.n << ",\"p\":" << prob.p
                  << ",\"procs\":1,\"total_s\":" << elapsed
                  << ",\"compute_s\":" << elapsed
                  << ",\"comm_s\":0.000000,\"comm_pct\":0.00"
                  << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
    }
    return 0;
}
