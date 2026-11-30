#!/bin/bash
# qdm-gputest.sh <tree> <tag> [pytest -k expr] - run ONE test file from a fork
# tree on GPU 0 next to the serving container, inside the test image. For
# tests the CPU runner (jump-test.sh) cannot reach: kernels that need a GPU.
# Used for tests/models/qwen4_exp/test_qsa_reference.py in the #58449 trial
# (runs/qsa-draft-meta-trial-20261130.txt).
# Like jump-test.sh, the image's compiled modules are copied next to the
# tree's Python files; on the CUDA platform the import chain also reaches the
# git submodules under vllm/third_party (FlashMLA), which the worktrees do not
# hold, so the image's copies are added where the tree has none.
# Log: /root/qwen38fn/runs/nd/logs/<tag>.log
set -u
TREE=$1; TAG=$2; K=${3:-}
L=/root/qwen38fn/runs/nd/logs; mkdir -p "$L"
KARG=(); [ -n "$K" ] && KARG=(-k "$K")
timeout 900 docker run --rm --gpus device=0 --cpus 4 --network none \
  -v "$TREE:/src:ro" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e PYTORCH_NVML_BASED_CUDA_CHECK=1 \
  -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
  --entrypoint bash vllm-jump-test:70b67cf8 -c '
    set -e
    cp -a /src /work
    D=$(dirname "$(python3 -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
    (cd "$D" && find . -name "*.so") | while read -r f; do
      mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
    done
    cp "$D/_version.py" /work/vllm/_version.py
    mkdir -p /work/vllm/third_party
    [ -d "$D/third_party" ] && cp -an "$D/third_party/." /work/vllm/third_party/
    cd /work
    python3 -c "import torch; print(\"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0))"
    python3 -m pytest -p no:cacheprovider tests/models/qwen4_exp/test_qsa_reference.py \
      -q --no-header -rfEs --tb=short "$@"
  ' -bash "${KARG[@]}" > "$L/$TAG.log" 2>&1
rc=$?
echo "rc=$rc"; grep -E "^cuda |[0-9]+ passed|[0-9]+ failed|no tests ran" "$L/$TAG.log" | tail -n 3
grep -E "^(FAILED|ERROR) " "$L/$TAG.log" | cut -c1-200 | head -n 12
exit $rc
