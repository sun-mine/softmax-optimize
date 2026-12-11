#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p results
python setup.py build_ext --inplace
python -m pytest tests/test_correctness.py -q --junitxml=results/kernel_tests.xml
python scripts/capture_environment.py
compute-sanitizer --tool memcheck --error-exitcode 1 python profiling/sanitize_kernels.py > results/memcheck.log 2>&1
compute-sanitizer --tool racecheck --error-exitcode 1 python profiling/sanitize_kernels.py > results/racecheck.log 2>&1
python benchmarks/benchmark_softmax.py --suite full --warmup 100 --repeats 1000
python benchmarks/benchmark_softmax.py --suite smoke --tune-blocks --warmup 10 --repeats 100 --output results/thread_sweep/kernel_results.csv
python benchmarks/tune_qwen_shapes.py
python tests/test_model_output.py --backends adaptive,fused --dispatch-table results/dispatch.json --decode-steps 16 --report-path results/model_custom_correctness.json
# Frozen numerical checks may fail; preserve negative evidence and still finish
# the performance study. The overall script exits nonzero if either fails.
quality_failed=0
python tests/test_model_output.py --dispatch-table results/dispatch.json --decode-steps 16 --report-path results/model_correctness.json || quality_failed=1
python tests/validate_long_context.py --dispatch-table results/dispatch.json || quality_failed=1
python profiling/diagnose_numerics.py
FASTSOFTMAX_DISPATCH_PATH=results/dispatch.json python benchmarks/benchmark_attention.py
python profiling/profile_model.py --dispatch-table results/dispatch.json --input-length 1024 --output-dir results/profile_prefill
python benchmarks/benchmark_qwen3.py --dispatch-table results/dispatch.json --batch-sizes 1,2,4,8 --output-lengths 32,64,128,256 --warmup 3 --repeats 10 --output-prefix results/model
python profiling/profile_model.py --dispatch-table results/dispatch.json --phase decode --input-length 512 --decode-tokens 16 --warmup 2 --repeats 1 --output-dir results/profile_decode
if [[ "${WITH_NVIDIA_PROFILERS:-0}" == 1 ]]; then
 sudo bash profiling/collect_ncu.sh
 sudo chown -R "$(id -u):$(id -g)" results/ncu
 bash profiling/profile_model.sh
 nsys stats --force-export=true --force-overwrite=true --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_gpu_proj_trace,nvtx_kern_sum --format csv --output results/nsys_stats results/qwen3_profile.nsys-rep
 python scripts/analyze_profiling.py
fi
python scripts/plot_results.py
python scripts/plot_model_results.py

python scripts/annotate_results.py
python scripts/build_report.py
echo "Requested experiments finished; frozen model quality failure=$quality_failed"
exit "$quality_failed"
