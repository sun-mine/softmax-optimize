#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
ncu --set full --target-processes all --kernel-name "regex:.*[Ss]oft[Mm]ax.*" --launch-skip 1 --launch-count 1 -o "${PROFILE_OUTPUT:-results/softmax_profile}" --force-overwrite python profiling/profile_kernel.py "$@"
