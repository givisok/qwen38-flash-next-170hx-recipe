#!/bin/bash
# tree_run.sh <tag> <tree> <gpu> <command...> - run a command inside the test
# image beside the serving container, with a fork tree as /work (the tree
# copied, the image's compiled modules added, PYTHONPATH=/work), on one GPU
# of the container's. EXTRA = a host directory bound at /extra read-only.
# Each argument after the GPU is one line of the command, so a pytest
# selection is ONE argument. EXTRA_RW = a host directory bound at /extra-rw
# read-write, for what the command writes out (2026-12-06: the prefix
# tokenization gate's reference prompts for the live gate).
# Nothing of the serving container is touched:
# another container, the tree only read.
# On CT 101: LOGDIR = where <tag>.log and <tag>.out go (default
# /root/qwen38fn/runs/nd/logs); the command file goes beside them.
# IMG = the image (default vllm-jump-test:f8d35134). MEM = the container's
# memory limit (default 16g); beside a serving stack with the PLE table
# mlocked, keep it under the holder's guard line (scripts/ple_lock.py).
set -u
TAG=$1; TREE=$2; GPU=$3; shift 3
L=${LOGDIR:-/root/qwen38fn/runs/nd/logs}; mkdir -p "$L"; T="$L/$TAG"
# the command through a file: nothing to quote on a docker command line
printf '%s\n' "$@" > "$L/$TAG.sh"
IMG=${IMG:-vllm-jump-test:f8d35134}
echo "$(date -u +%FT%TZ) tree $TREE, GPU $GPU, image $IMG" > "$T.out"
timeout 1500 docker run --rm --gpus "device=$GPU" --cpus 4 --network none --memory "${MEM:-16g}" \
  -v "$TREE:/src:ro" -v "$L/$TAG.sh:/cmd.sh:ro" \
  ${EXTRA:+-v "$EXTRA:/extra:ro"} \
  ${EXTRA_RW:+-v "$EXTRA_RW:/extra-rw:rw"} \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e PYTORCH_NVML_BASED_CUDA_CHECK=1 -e VLLM_MARLIN_MOE_CANONICAL_ORDER=1 \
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
    [ -d "$D/third_party" ] && cp -an "$D/third_party/." /work/vllm/third_party/ 2>/dev/null
    cd /work
    export PYTHONPATH=/work
    bash /cmd.sh
  ' > "$T.log" 2>&1
rc=$?
echo "rc=$rc" >> "$T.out"
tail -1 "$T.out"
exit $rc
