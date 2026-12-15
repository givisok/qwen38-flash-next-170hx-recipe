#!/bin/bash
# w62-normbench.sh - hc_combine_norm of two trees beside the serving stack
# (GPU 1, 5 GB, no network, one container at a time): the reverted tree
# (production's kernel) and the 12-14 candidate's (upstream's #72079), each in
# the candidate's image with the tree's Python files over the package;
# hc_norm_bench.py's table (accuracy against float64, time a call) twice.
# Runs in CT 101; reads nothing of the serving stack but its health.
set -u
B=$(dirname "$(readlink -f "$0")")
IMAGE=${IMAGE:-vllm-jump-test:44d15cc4}
for pair in "r1:/root/src/vllm-jump/w62-r1" "cand:/root/src/vllm-jump/watch-20261214-fork"; do
  name=${pair%%:*}; tree=${pair#*:}
  echo "== $name: $tree at $(git -C "$tree" rev-parse --short=10 HEAD), clean=[$(git -C "$tree" status --porcelain | wc -l)]"
  timeout --foreground 900 docker run --rm --gpus device=1 --network none --memory 5g --shm-size 4g --cpus 4 \
    -v "$tree/vllm:/src/vllm:ro" -v "$B/hc_norm_bench.py:/bench/hc_norm_bench.py:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint bash "$IMAGE" -c '
      set -e
      P=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").origin)")
      D=$(dirname "$P"); mkdir -p /work && cp -a "$D" /work/
      tar -C /src/vllm --exclude=.git -cf - . | tar -C /work/vllm -xf -
      cd /work; export PYTHONPATH=/work
      echo "   the kernel in this tree: $(grep -cE "NUM_TILES: tl.constexpr" vllm/models/qwen4_exp/nvidia/ops/hc.py) tiled norm kernel(s) (1 = the kernel of production, 0 = upstream #72079)"
      python3 /bench/hc_norm_bench.py
    ' < /dev/null 2>&1 | grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-200
  echo "   rc=${PIPESTATUS[0]}"
done
echo "clock $(TZ=Europe/Moscow date +%T) MSK; health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
