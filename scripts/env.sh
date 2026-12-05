#!/usr/bin/env bash
# Source this file from any working directory. All new caches stay in the project.
export SOFTMAX_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
_softmax_toolchain="$SOFTMAX_PROJECT_ROOT/.toolchain/usr"
export CUDA_HOME=/usr/local/cuda
export CC="$_softmax_toolchain/bin/gcc-12"
export CXX="$_softmax_toolchain/bin/g++-12"
export CUDAHOSTCXX="$CXX"
export GCC_EXEC_PREFIX="$_softmax_toolchain/lib/gcc/"
export COMPILER_PATH="$_softmax_toolchain/lib/gcc/x86_64-linux-gnu/12:$_softmax_toolchain/bin"
export CPLUS_INCLUDE_PATH="$_softmax_toolchain/include/c++/12:$_softmax_toolchain/include/x86_64-linux-gnu/c++/12:$_softmax_toolchain/include/c++/12/backward"
export LIBRARY_PATH="$_softmax_toolchain/lib/gcc/x86_64-linux-gnu/12:$_softmax_toolchain/lib/x86_64-linux-gnu:$_softmax_toolchain/lib"
export PATH="$SOFTMAX_PROJECT_ROOT/.venv/bin:$_softmax_toolchain/bin:$CUDA_HOME/bin:/home/shipl/data/conda/envs/llama_factory/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=4
export PYTHONPATH="$SOFTMAX_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$SOFTMAX_PROJECT_ROOT/.runtime/tmp"
export XDG_CACHE_HOME="$SOFTMAX_PROJECT_ROOT/.cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_OFFLINE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$PYTHONPYCACHEPREFIX" "$HF_HOME"
unset _softmax_toolchain
