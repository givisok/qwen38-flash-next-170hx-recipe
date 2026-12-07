#!/bin/bash
# jump-test.sh - run pytest from a vLLM source tree inside the nightly image,
# CPU only (no GPU is passed, no network). Used for the base-jump prep: the
# tree is a worktree of the fork repo on a jump/* branch.
#
# usage: jump-test.sh <tree> <logfile> [pytest args...]
#   env IMG   image (default: vllm-jump-test:70b67cf8 = the nightly the jump
#             targets plus tests/conftest.py's own imports, see
#             runs/base-jump-prep-20261128.txt)
#   env CPUS  cpu quota of the container (default 6)
#   env TMO    seconds before the run is killed (default 1800)
#   env HF_CACHE  directory with a huggingface_hub cache (mounted read-only as
#             HF_HOME; the parser tests load the public Qwen/Qwen3-32B
#             tokenizer from it). Unset = no cache, offline.
#   env MODELS_DIR  the models directory, mounted read-only at /models (the
#             fork's canary battery reads the served model's tokenizer from
#             /models/qwen38fn-awq-g32). Unset = not mounted.
#   env INTERP  1 = Triton's interpreter on CPU (TRITON_INTERPRET=1), for the
#             kernel tests of a machine without a GPU.
#   env MEM    memory limit of the container (docker --memory; default: none).
#             Give one beside a serving stack whose PLE table is mlocked: the
#             table's holder releases its lock when the CT's anon pages pass a
#             line (scripts/ple_lock.py, the guard), and a suite's pages count
#             there (2026-12-07: 11.9 GiB anon, the line at 17.7).
# Prints the pytest summary line and the first FAILED/ERROR lines; the whole
# output goes to <logfile>. Exit status = pytest's.
#
# How it works: the image installs vLLM into dist-packages (not editable) and
# holds no source tree, so the tests are run against the mounted tree itself:
# it is copied to a writable layer, the compiled modules of the image and its
# _version.py are copied next to the Python files, and `python -m pytest` runs
# from the tree root (cwd is sys.path[0], so `import vllm` and `import tests`
# resolve to the tree, never to dist-packages). The container always runs as
# a CPU platform (VLLM_TARGET_DEVICE=cpu, the switch upstream's own CPU-only
# CI jobs use), so a run gives the same result on a machine with GPUs and
# without; the empty CUDA_VISIBLE_DEVICES keeps vLLM from disabling Triton.
set -u
TREE=$(realpath "${1:?tree}") || exit 2
LOG=${2:?logfile}
shift 2
IMG=${IMG:-vllm-jump-test:70b67cf8}
CPUS=${CPUS:-6}
mkdir -p "$(dirname "$LOG")"
M=()
[ -n "${HF_CACHE:-}" ] && M+=(-v "$HF_CACHE:/hf/hub:ro" -e HF_HOME=/hf)
[ -n "${MODELS_DIR:-}" ] && M+=(-v "$MODELS_DIR:/models:ro")
[ -n "${MEM:-}" ] && M+=(--memory "$MEM")
# INTERP=1: run the Triton kernels through Triton's interpreter on CPU
# tensors (slow, but it needs no GPU).
[ "${INTERP:-0}" = 1 ] && M+=(-e TRITON_INTERPRET=1)
timeout "${TMO:-1800}" docker run --rm --network none --cpus "$CPUS" \
  -v "$TREE:/src:ro" "${M[@]}" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_TARGET_DEVICE=cpu -e CUDA_VISIBLE_DEVICES= \
  -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
  --entrypoint bash "$IMG" -c '
    set -e
    cp -a /src /work
    D=$(dirname "$(python3 -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
    (cd "$D" && find . -name "*.so") | while read -r f; do
      mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
    done
    cp "$D/_version.py" /work/vllm/_version.py
    cd /work
    # One module that cannot even be imported (needs a driver, an AMD build)
    # must not hide the rest of the suite.
    python3 -m pytest -p no:cacheprovider "$@" -q --no-header -rfEs --tb=short \
      --continue-on-collection-errors
  ' -bash "$@" > "$LOG" 2>&1
rc=$?
grep -E " in [0-9.]+s( =+)?$|=+ no tests ran|^[0-9]+ (passed|failed|error)" "$LOG" | tail -n 1
grep -E "^(FAILED|ERROR) " "$LOG" | cut -c1-220 | head -n "${FAILS:-25}"
exit $rc
