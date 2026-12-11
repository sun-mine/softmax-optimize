#!/usr/bin/env bash
# Run after all unprofiled benchmarks finish. Hardware counters require sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p results/ncu
for variant in pytorch vectorized; do
 PROFILE_OUTPUT="results/ncu/${variant}_float16_8192_1025" bash profiling/profile_kernel.sh --variant "$variant" --dtype float16 --rows 8192 --cols 1025 > "results/ncu/${variant}_float16_8192_1025.log" 2>&1
 ncu --import "results/ncu/${variant}_float16_8192_1025.ncu-rep" --page raw --csv > "results/ncu/${variant}_float16_8192_1025.csv"
done
for variant in pytorch block vectorized online; do
 PROFILE_OUTPUT="results/ncu/${variant}_float32_4096_4096" bash profiling/profile_kernel.sh --variant "$variant" --dtype float32 --rows 4096 --cols 4096 > "results/ncu/${variant}_float32_4096_4096.log" 2>&1
 ncu --import "results/ncu/${variant}_float32_4096_4096.ncu-rep" --page raw --csv > "results/ncu/${variant}_float32_4096_4096.csv"
done
