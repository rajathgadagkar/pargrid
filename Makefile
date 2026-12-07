CXX      := g++
MPICXX   := mpicxx
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra

BUILD_DIR := build

SEQ_BINS := $(BUILD_DIR)/matmul_seq $(BUILD_DIR)/bitonic_seq
MPI_BINS := $(BUILD_DIR)/matmul_row_row $(BUILD_DIR)/matmul_col_row $(BUILD_DIR)/bitonic_sort

.PHONY: all seq mpi clean test

all: seq mpi

seq: $(SEQ_BINS)

mpi: $(MPI_BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/matmul_seq: src/seq/matmul_seq.cpp src/common/matrix_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/bitonic_seq: src/seq/bitonic_seq.cpp src/common/matrix_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/matmul_row_row: src/mpi/matmul_row_row.cpp src/common/matrix_io.hpp | $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/matmul_col_row: src/mpi/matmul_col_row.cpp src/common/matrix_io.hpp | $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/bitonic_sort: src/mpi/bitonic_sort.cpp src/common/matrix_io.hpp | $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) -o $@ $<

test: all
	pytest -v tests/

clean:
	rm -rf $(BUILD_DIR)
