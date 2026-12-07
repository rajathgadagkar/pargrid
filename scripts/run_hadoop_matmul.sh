#!/usr/bin/env bash
# Apache Hadoop Streaming Launcher for Row-Row Matrix Multiplication
# Usage: bash scripts/run_hadoop_matmul.sh <hdfs_matrix_a_tsv> <local_matrix_b_txt> <hdfs_output_dir> [num_reducers]

set -euo pipefail

INPUT_A_HDFS="${1:?Usage: $0 <hdfs_matrix_a_tsv> <local_matrix_b_txt> <hdfs_output_dir> [num_reducers]}"
MATRIX_B_LOCAL="${2:?Missing local matrix_b.txt path}"
OUTPUT_HDFS="${3:?Missing HDFS output dir}"
NUM_REDUCERS="${4:-1}"

HADOOP_STREAMING_JAR="${HADOOP_STREAMING_JAR:-$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.3.6.jar}"
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

hdfs dfs -rm -r -f "$OUTPUT_HDFS" || true

hadoop jar "$HADOOP_STREAMING_JAR" \
    -D mapreduce.job.name="ParGrid-RowRow-MatMul" \
    -D mapreduce.job.reduces="$NUM_REDUCERS" \
    -files "$MATRIX_B_LOCAL#matrix_b.txt,$SCRIPT_DIR/src/mapreduce/matmul_mapper.py,$SCRIPT_DIR/src/mapreduce/matmul_reducer.py" \
    -mapper "python3 matmul_mapper.py --matrix-b matrix_b.txt" \
    -reducer "python3 matmul_reducer.py" \
    -input "$INPUT_A_HDFS" \
    -output "$OUTPUT_HDFS"

echo "Hadoop Streaming Row-Row MatMul complete. Output at $OUTPUT_HDFS"
