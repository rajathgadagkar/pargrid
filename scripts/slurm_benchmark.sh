#!/usr/bin/env bash
#SBATCH --job-name=pargrid-mpi-benchmark
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=pargrid_bench_%j.log
#SBATCH --error=pargrid_bench_%j.err

set -euo pipefail

echo "========================================="
echo "ParGrid SLURM Benchmark"
echo "Job ID: $SLURM_JOB_ID | Nodes: $SLURM_NNODES | Tasks: $SLURM_NTASKS"
echo "========================================="

make all
python3 benchmarks/run_benchmarks.py --procs 1 2 4 8
python3 benchmarks/plot_results.py
