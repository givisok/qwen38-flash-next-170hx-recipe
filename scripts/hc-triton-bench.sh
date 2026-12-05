#!/bin/bash
# hc-triton-bench.sh <tree> <tag> [bench args] - the HC up+gate-mix microbench
# (hc-triton-bench.py beside this script) on a GPU next to the serving
# container, inside the test image, from a vLLM tree: GPU 1 by default (HB_GPU
# to change). Same mechanics as hc-gputest.sh; the serving container is never
# touched. The serving load is printed before and after: a point taken while
# a request ran is not a clean point.
#   inside CT 101: bash runs/nd/hc-triton-bench.sh /root/src/vllm-jump/stock-next <tag>
# Log: /root/qwen38fn/runs/nd/logs/<tag>.log; the script prints the package it got.
set -u
TREE=$1; TAG=$2; shift 2
L=/root/qwen38fn/runs/nd/logs; mkdir -p "$L"
GPU=${HB_GPU:-1}
IMG=${IMG:-vllm-jump-test:f8d35134}
B=$(dirname "$(readlink -f "$0")")/${HB_SCRIPT:-hc-triton-bench.py}
# shellcheck disable=SC1091
source /root/.qwen38fn_env
load() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics \
  | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
echo "$(date -u +%FT%TZ) tree $TREE, image $IMG, GPU $GPU; serving load before: $(load)"
echo "gpus: $(nvidia-smi --query-gpu=index,name,memory.used,memory.total,clocks.sm --format=csv,noheader | tr '\n' ';')"
timeout 900 docker run --rm --gpus "device=$GPU" --cpus 4 --network none --memory 8g \
  -v "$TREE:/src:ro" -v "$B:/bench.py:ro" \
  -e HC_MEM_FRACTION=${HC_MEM_FRACTION:-0.05} \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e PYTORCH_NVML_BASED_CUDA_CHECK=1 \
  -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
  --entrypoint bash "$IMG" -c '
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
    # /work on the path: a script run by path would import the package of the image
    PYTHONPATH=/work python3 /bench.py "$@"
  ' bench "$@" > "$L/$TAG.log" 2>&1
rc=$?
echo "rc=$rc"
grep -viE 'bearer|api[_-]?key' "$L/$TAG.log" | tail -n 30
echo "$(date -u +%FT%TZ) serving load after: $(load)"
exit $rc
