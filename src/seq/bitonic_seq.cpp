#include "../common/matrix_io.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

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

    std::vector<int64_t> arr;
    if (gen_mode) {
        arr = pargrid::generate_sequence(N, seed);
    } else if (!input_file.empty()) {
        arr = pargrid::read_sequence_file(input_file);
    } else {
        arr = pargrid::read_sequence_stream(std::cin);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::sort(arr.begin(), arr.end());
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (print_out) {
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) std::cout << ' ';
            std::cout << arr[i];
        }
        std::cout << '\n';
    }
    if (bench_mode) {
        uint64_t csum = pargrid::matrix_checksum(arr);
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"algo\":\"bitonic_seq\",\"N\":" << arr.size()
                  << ",\"procs\":1,\"total_s\":" << elapsed
                  << ",\"compute_s\":" << elapsed
                  << ",\"comm_s\":0.000000,\"comm_pct\":0.00"
                  << ",\"checksum\":\"" << std::hex << csum << std::dec << "\"}\n";
    }
    return 0;
}
