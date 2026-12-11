#!/usr/bin/env bash
# Build a project-local Ubuntu toolchain and test environment without sudo.

set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLCHAIN_ROOT="$PROJECT_ROOT/.toolchain"
VENV_DIR="$PROJECT_ROOT/.venv"
CACHE_ROOT="$PROJECT_ROOT/.cache"
RUNTIME_ROOT="$PROJECT_ROOT/.runtime"
export TMPDIR="$RUNTIME_ROOT/tmp"
export XDG_CACHE_HOME="$CACHE_ROOT"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"
export PIP_DISABLE_PIP_VERSION_CHECK=1

BASE_PYTHON="${SOFTMAX_BASE_PYTHON:-/home/shipl/data/conda/envs/llama_factory/bin/python}"
PYTEST_VERSION="9.2.0"
INICONFIG_VERSION="2.3.1"
PLUGGY_VERSION="1.7.0"
TOMLI_VERSION="2.5.0"
PACKAGES=(
  gcc-12
  g++-12
  cpp-12
  libgcc-12-dev
  libstdc++-12-dev
  libstdc++6
)

die() {
  printf 'bootstrap_local.sh: error: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "required command '$1' was not found"
}

require_command apt-get
require_command dpkg-deb
[[ -x "$BASE_PYTHON" ]] || die "base Python is not executable: $BASE_PYTHON (override with SOFTMAX_BASE_PYTHON=/path/to/python)"

mkdir -p \
  "$TOOLCHAIN_ROOT" \
  "$TMPDIR" \
  "$PIP_CACHE_DIR" \
  "$PYTHONPYCACHEPREFIX" \
  "$CACHE_ROOT/apt/archives/partial"

STAGE_DIR="$(mktemp -d "$TOOLCHAIN_ROOT/.bootstrap.XXXXXXXX")"
DOWNLOAD_DIR="$STAGE_DIR/downloads"
EXTRACT_DIR="$STAGE_DIR/extract"
mkdir -p "$DOWNLOAD_DIR" "$EXTRACT_DIR"

cleanup() {
  local status=$?
  if (( status != 0 )); then
    if [[ -e "$STAGE_DIR/venv.previous" || -L "$STAGE_DIR/venv.previous" ]]; then
      rm -rf -- "$VENV_DIR"
      mv -- "$STAGE_DIR/venv.previous" "$VENV_DIR"
    elif [[ -e "$STAGE_DIR/venv.no_previous" ]]; then
      rm -rf -- "$VENV_DIR"
    fi
    if [[ -e "$STAGE_DIR/usr.previous" || -L "$STAGE_DIR/usr.previous" ]]; then
      rm -rf -- "$TOOLCHAIN_ROOT/usr"
      mv -- "$STAGE_DIR/usr.previous" "$TOOLCHAIN_ROOT/usr"
    elif [[ -e "$STAGE_DIR/usr.no_previous" ]]; then
      rm -rf -- "$TOOLCHAIN_ROOT/usr"
    fi
  fi
  rm -rf -- "$STAGE_DIR"
  exit "$status"
}
trap cleanup EXIT

printf 'Downloading project-local compiler packages...\n'
(
  cd "$DOWNLOAD_DIR"
  DEBIAN_FRONTEND=noninteractive apt-get \
    -o "Dir::Cache=$CACHE_ROOT/apt" \
    -o "Dir::Cache::archives=$CACHE_ROOT/apt/archives" \
    download "${PACKAGES[@]}"
)

shopt -s nullglob
DEBS=("$DOWNLOAD_DIR"/*.deb)
shopt -u nullglob
(( ${#DEBS[@]} > 0 )) || die "apt-get download produced no .deb files"

declare -A package_counts=()
for deb in "${DEBS[@]}"; do
  package_name="$(dpkg-deb -f "$deb" Package)" || die "cannot read package metadata: $deb"
  package_arch="$(dpkg-deb -f "$deb" Architecture)" || die "cannot read package architecture: $deb"
  [[ "$package_arch" == "amd64" || "$package_arch" == "all" ]] \
    || die "unsupported package architecture '$package_arch' in $deb; this bootstrap supports amd64 only"
  package_counts["$package_name"]=$(( ${package_counts["$package_name"]:-0} + 1 ))
done

for package_name in "${PACKAGES[@]}"; do
  count="${package_counts["$package_name"]:-0}"
  (( count == 1 )) || die "expected exactly one $package_name package, found $count; refusing to mix package versions"
done
(( ${#DEBS[@]} == ${#PACKAGES[@]} )) || die "download contained unexpected .deb files; refusing to extract a mixed package set"

printf 'Extracting packages inside %s...\n' "$TOOLCHAIN_ROOT"
for deb in "${DEBS[@]}"; do
  dpkg-deb -x "$deb" "$EXTRACT_DIR"
done

[[ -x "$EXTRACT_DIR/usr/bin/gcc-12" ]] || die "downloaded packages do not contain usr/bin/gcc-12"
[[ -x "$EXTRACT_DIR/usr/bin/g++-12" ]] || die "downloaded packages do not contain usr/bin/g++-12"
STAGED_LINKER_LIB="$EXTRACT_DIR/usr/lib/gcc/x86_64-linux-gnu/12/libstdc++.so"
STAGED_RUNTIME_LIB="$EXTRACT_DIR/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
[[ -e "$STAGED_LINKER_LIB" ]] || die "downloaded toolchain lacks a resolvable $STAGED_LINKER_LIB"
[[ -e "$STAGED_RUNTIME_LIB" ]] || die "downloaded toolchain lacks a resolvable $STAGED_RUNTIME_LIB"
STAGED_LINKER_TARGET="$(readlink -e "$STAGED_LINKER_LIB")" \
  || die "cannot resolve the staged libstdc++.so linker target"
STAGED_RUNTIME_TARGET="$(readlink -e "$STAGED_RUNTIME_LIB")" \
  || die "cannot resolve the staged libstdc++.so.6 runtime target"
[[ "$STAGED_LINKER_TARGET" == "$EXTRACT_DIR/usr/"* ]] \
  || die "staged libstdc++.so resolves outside the downloaded toolchain"
[[ "$STAGED_RUNTIME_TARGET" == "$EXTRACT_DIR/usr/"* ]] \
  || die "staged libstdc++.so.6 resolves outside the downloaded toolchain"

if [[ -e "$TOOLCHAIN_ROOT/usr" || -L "$TOOLCHAIN_ROOT/usr" ]]; then
  mv -- "$TOOLCHAIN_ROOT/usr" "$STAGE_DIR/usr.previous"
else
  : > "$STAGE_DIR/usr.no_previous"
fi
mv -- "$EXTRACT_DIR/usr" "$TOOLCHAIN_ROOT/usr"

[[ -x "$TOOLCHAIN_ROOT/usr/bin/gcc-12" ]] || die "project-local gcc-12 is not executable after promotion"
[[ -x "$TOOLCHAIN_ROOT/usr/bin/g++-12" ]] || die "project-local g++-12 is not executable after promotion"
[[ -e "$TOOLCHAIN_ROOT/usr/lib/gcc/x86_64-linux-gnu/12/libstdc++.so" ]] \
  || die "project-local libstdc++.so linker target is unavailable after promotion"
[[ -e "$TOOLCHAIN_ROOT/usr/lib/x86_64-linux-gnu/libstdc++.so.6" ]] \
  || die "project-local libstdc++.so.6 runtime target is unavailable after promotion"

rm -rf -- "$TOOLCHAIN_ROOT/downloads"
mv -- "$DOWNLOAD_DIR" "$TOOLCHAIN_ROOT/downloads"

printf 'Creating project virtual environment from %s...\n' "$BASE_PYTHON"
if [[ -e "$VENV_DIR" || -L "$VENV_DIR" ]]; then
  mv -- "$VENV_DIR" "$STAGE_DIR/venv.previous"
else
  : > "$STAGE_DIR/venv.no_previous"
fi
"$BASE_PYTHON" -m venv --system-site-packages "$VENV_DIR" \
  || die "failed to create .venv; ensure the selected Python provides the venv module"
[[ -x "$VENV_DIR/bin/python" ]] || die "virtual environment Python was not created"

printf 'Installing pytest==%s only inside .venv...\n' "$PYTEST_VERSION"
"$VENV_DIR/bin/python" -m pip install --ignore-installed \
  "pytest==$PYTEST_VERSION" \
  "iniconfig==$INICONFIG_VERSION" \
  "pluggy==$PLUGGY_VERSION" \
  "tomli==$TOMLI_VERSION"
"$VENV_DIR/bin/python" -c "from importlib.metadata import version; expected={'pytest':'$PYTEST_VERSION','iniconfig':'$INICONFIG_VERSION','pluggy':'$PLUGGY_VERSION','tomli':'$TOMLI_VERSION'}; assert all(version(name) == wanted for name, wanted in expected.items())" \
  || die "pytest version verification failed inside .venv"
"$VENV_DIR/bin/pytest" --version >/dev/null \
  || die "pytest console entry point verification failed inside .venv"

printf '\nBootstrap complete. Next steps:\n'
printf '  source %q\n' "$PROJECT_ROOT/scripts/env.sh"
printf '  python setup.py build_ext --inplace\n'
printf '  python -m pytest tests/test_correctness.py -q\n'
