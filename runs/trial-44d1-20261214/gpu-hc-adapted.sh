#!/bin/bash
# gpu-hc-adapted.sh - the fork's small-M dispatch test once more on the
# candidate's tree with the adapted test (c06ee9e954, on top of the measured
# 5b7ad70648): the container of base-trial.sh's gputest, on GPU 1 beside the
# serving production, capped at 5g and 4 cpus. The tree is read-only here;
# the server is not touched.
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
F=/root/src/vllm-jump/watch-20261214-fork
IMG=vllm-jump-test:44d15cc4
T=tests/models/qwen4_exp/test_hc_small_m_sm80.py
LOG=$J/gpu-fork-hc-small-m-sm80-adapted-$(date -u +%Y%m%dT%H%M%SZ).log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/gpu-hc-adapted.out"; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "NOT STARTED: nothing serves"; exit 1; }
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || { say "NOT STARTED: another container runs"; exit 1; }
[ "$(git -C "$F" rev-parse --short=10 HEAD)" = c06ee9e954 ] || { say "NOT STARTED: the tree is at $(git -C "$F" rev-parse --short=10 HEAD)"; exit 1; }
say "the test on $IMG, the tree at c06ee9e954, GPU 1, 5g, 4 cpus"
timeout --foreground 900 docker run --rm --gpus "device=1" --cpus 4 --network none \
  --memory 5g --shm-size 4g \
  -v "$F:/src:ro" \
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
    python3 -c "import torch; print(\"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), round(torch.cuda.mem_get_info()[0]/2**30, 1), \"GiB free\")"
    python3 -m pytest -p no:cacheprovider "$TEST" -q --no-header -rfEs --tb=short
  ' hc "$T" > "$LOG" 2>&1
rc=$?
say "rc=$rc :: $(grep -E '^cuda |[0-9]+ passed|[0-9]+ failed|no tests ran' "$LOG" | tr '\n' ';' | cut -c1-220)"
grep -E '^(FAILED|ERROR) ' "$LOG" | cut -c1-200 | head -n 12 | while read -r l; do say "  $l"; done
say "log: $LOG; health after: $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
