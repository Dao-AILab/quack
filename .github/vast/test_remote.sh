set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# Keep TMPDIR outside the checkout: nested pytest sessions must not
# discover this repository's pyproject.toml and change their node IDs.
git init -q "$work/repo"
cd "$work/repo"
git fetch --no-tags --depth=1 "$REPO_URL" "$SHA"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SHA"
export PYTHONNOUSERSITE=1 TORCHINDUCTOR_COMPILE_THREADS=1 TRITON_DEFAULT_FP_FUSION=1
if [[ $REUSE == true ]]; then
  export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" TMPDIR="$work/tmp"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  # PyTorch disables CUDA kernel caching if XDG_CACHE_HOME doesn't exist.
  mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TMPDIR"
  python3 -m venv --system-site-packages --without-pip "$work/venv"
  source "$work/venv/bin/activate"
fi
python3 -m pip install --break-system-packages --no-deps --no-build-isolation -q -e .
python3 -m pip check
# Build and load the native dispatch extension before the xdist workers start, and
# require it: under QUACK_DISPATCH=native nothing can quietly run the Python runtime.
export QUACK_DISPATCH=native
python3 -c 'from quack.dispatch.native import load; load()'
python3 -m pytest tests/ -n "$PYTEST_WORKERS" --dist worksteal --max-worker-restart 2 \
  --async-compile="$COMPILE_JOBS" --async-compile-strict || {
    rc=$?
    # Distinguish pytest's TESTS_FAILED (1) from setup/transport errors.
    if [[ $rc == 1 ]]; then exit 41; fi
    exit "$rc"
  }
