#!/usr/bin/env bash
# Supplemental Systems capture. Use a NEW, project-local directory.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
out_dir="${1:?Usage: bash scripts/capture_process_nsys.sh reports/new_trace_directory}"
python - "$out_dir" <<'PY'
from pathlib import Path
import sys
root=Path.cwd().resolve(); target=Path(sys.argv[1]).resolve()
if root not in target.parents:
    raise SystemExit("Output directory must be inside this project")
if target.exists() and any(target.iterdir()):
    raise SystemExit("Output directory is not empty; choose a new directory")
target.mkdir(parents=True,exist_ok=True)
PY
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite=false -o "$out_dir/qwen3_v2_profile" \
  python profiling/trace_model.py --input-length 1024 --decode-tokens 8 \
  > "$out_dir/nsys_v2_capture.log" 2>&1
nsys stats --report nvtx_gpu_proj_trace,cuda_api_sum,nvtx_kern_sum \
  --format csv --output "$out_dir/v2_stats" "$out_dir/qwen3_v2_profile.nsys-rep" \
  > "$out_dir/nsys_v2_export.log" 2>&1

