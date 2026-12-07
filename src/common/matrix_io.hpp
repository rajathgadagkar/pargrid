#ifndef PARGRID_MATRIX_IO_HPP
#define PARGRID_MATRIX_IO_HPP

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pargrid {

struct MatrixProblem {
    int m = 0;
    int n = 0;
    int p = 0;
    std::vector<int64_t> A; // m x n row-major
    std::vector<int64_t> B; // n x p row-major
};

inline MatrixProblem generate_matrices(int m, int n, int p, uint64_t seed = 42,
                                       int lo = -10, int hi = 10) {
    MatrixProblem prob;
    prob.m = m;
    prob.n = n;
    prob.p = p;
    prob.A.resize(static_cast<size_t>(m) * n);
    prob.B.resize(static_cast<size_t>(n) * p);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> dist(lo, hi);
    for (auto &x : prob.A) x = dist(rng);
    for (auto &x : prob.B) x = dist(rng);
    return prob;
}

inline MatrixProblem read_matrices_stream(std::istream &in) {
    MatrixProblem prob;
    if (!(in >> prob.m >> prob.n >> prob.p)) {
        throw std::runtime_error("Failed to read matrix dimensions m n p");
    }
    if (prob.m <= 0 || prob.n <= 0 || prob.p <= 0) {
        throw std::runtime_error("Matrix dimensions must be positive");
    }
    prob.A.resize(static_cast<size_t>(prob.m) * prob.n);
    prob.B.resize(static_cast<size_t>(prob.n) * prob.p);
    for (auto &x : prob.A) {
        if (!(in >> x)) throw std::runtime_error("Failed to read matrix A");
    }
    for (auto &x : prob.B) {
        if (!(in >> x)) throw std::runtime_error("Failed to read matrix B");
    }
    return prob;
}

inline MatrixProblem read_matrices_file(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open matrix file: " + path);
    return read_matrices_stream(ifs);
}

inline void print_matrix(const std::vector<int64_t> &C, int m, int p,
                         std::ostream &out = std::cout) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            if (j > 0) out << ' ';
            out << C[static_cast<size_t>(i) * p + j];
        }
        out << '\n';
    }
}

inline uint64_t matrix_checksum(const std::vector<int64_t> &M) {
    // FNV-1a 64-bit hash over exact 64-bit values for fast verification
    uint64_t h = 14695981039346656037ULL;
    for (int64_t v : M) {
        uint64_t u = static_cast<uint64_t>(v);
        h ^= u;
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::vector<int64_t> generate_sequence(size_t N, uint64_t seed = 42,
                                              int64_t lo = -1000000,
                                              int64_t hi = 1000000) {
    std::vector<int64_t> arr(N);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> dist(lo, hi);
    for (auto &x : arr) x = dist(rng);
    return arr;
}

inline std::vector<int64_t> read_sequence_stream(std::istream &in) {
    size_t N = 0;
    if (!(in >> N)) throw std::runtime_error("Failed to read sequence length N");
    std::vector<int64_t> arr(N);
    for (size_t i = 0; i < N; ++i) {
        if (!(in >> arr[i])) throw std::runtime_error("Failed to read sequence element");
    }
    return arr;
}

inline std::vector<int64_t> read_sequence_file(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open sequence file: " + path);
    return read_sequence_stream(ifs);
}

inline bool is_power_of_two(size_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

} // namespace pargrid

#endif // PARGRID_MATRIX_IO_HPP
