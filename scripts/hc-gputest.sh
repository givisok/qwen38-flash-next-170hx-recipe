#!/bin/bash
# hc-gputest.sh <tree> <tag> <test file> [pytest args] - run ONE test file from
# a fork tree on a GPU next to the serving container, inside the test image
# (GPU 1 by default, HB_GPU to change; the serving container is never touched;
# the image from IMG, default the production one).
# Same mechanics as qdm-gputest.sh: the image's compiled modules are copied
# next to the tree's Python files, the third_party submodules where the tree
# has none. Log: /root/qwen38fn/runs/nd/logs/<tag>.log
set -u
TREE=$1; TAG=$2; TEST=${3:?test file}; shift 3
L=/root/qwen38fn/runs/nd/logs; mkdir -p "$L"
GPU=${HB_GPU:-1}
IMG=${IMG:-vllm-jump-test:f8d35134}
timeout 900 docker run --rm --gpus "device=$GPU" --cpus 4 --network none --memory 8g \
  -v "$TREE:/src:ro" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e PYTORCH_NVML_BASED_CUDA_CHECK=1 \
  -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
  --entrypoint bash "$IMG" -c '
    set -e
    TEST="$1"; shift
    cp -a /src /work
    D=$(dirname "$(python3 -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
    (cd "$D" && find . -name "*.so") | while read -r f; do
      mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
    done
    cp "$D/_version.py" /work/vllm/_version.py
    mkdir -p /work/vllm/third_party
    [ -d "$D/third_party" ] && cp -an "$D/third_party/." /work/vllm/third_party/
    cd /work
    python3 -c "import torch; print(\"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
    python3 -m pytest -p no:cacheprovider "$TEST" -q --no-header -rfEs --tb=short "$@"
  ' hc "$TEST" "$@" > "$L/$TAG.log" 2>&1
rc=$?
echo "rc=$rc"; grep -E "^cuda |[0-9]+ passed|[0-9]+ failed|no tests ran" "$L/$TAG.log" | tail -n 3
grep -E "^(FAILED|ERROR) " "$L/$TAG.log" | cut -c1-200 | head -n 12
exit $rc
