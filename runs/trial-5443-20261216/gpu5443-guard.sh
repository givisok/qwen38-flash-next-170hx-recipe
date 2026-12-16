#!/bin/bash
# gpu5443-guard.sh - the fork's small-M dispatch test file once on the trial
# tree of 2026-12-17 (the candidate 5443de9e + the hand port of the fork, the
# watch's worktree jump/watch-20261215 at 29319c7f57, with the revert of
# #72079 and the guard test for it in this very file): the container of
# base-trial.sh's gputest, on GPU 1 beside the serving production, capped at
# 5g and 4 cpus. Expected on the trial tree: 28 passed. This is
# runs/trial-64-20261215/gpu64-guard.sh with the names of this trial - the
# pre-flight by day (a guard test that reads a kernel's source is read on the
# GPU both ways before a trial: inspect.getsource raises TypeError on a
# JITFunction, lesson 88). The tree is read-only here; the server is not
# touched. Run when nothing measures the serving stack (a side container
# costs the lanes a little).
# Knobs: F and HEAD64 (another tree and its commit), IMG (the candidate's
# image), ONE (a standalone test file, mounted at
# /extra/test_hc_norm_form.py and run instead of the tree's file: on a tree
# without the revert it must go red on the kernel's lines).
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
F=${F:-/root/src/vllm-jump/watch-20261215-fork}
HEAD64=${HEAD64:-29319c7f57}
IMG=${IMG:-vllm-jump-test:5443de9e}
T=${ONE:+/extra/test_hc_norm_form.py}
T=${T:-tests/models/qwen4_exp/test_hc_small_m_sm80.py}
LOG=$J/gpu-fork-hc-small-m-sm80-trial5443-$(date -u +%Y%m%dT%H%M%SZ).log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/gpu5443-guard.out"; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "NOT STARTED: nothing serves"; exit 1; }
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || { say "NOT STARTED: another container runs"; exit 1; }
[ "$(git -C "$F" rev-parse --short=10 HEAD)" = "$HEAD64" ] || { say "NOT STARTED: the tree is at $(git -C "$F" rev-parse --short=10 HEAD), not at $HEAD64"; exit 1; }
say "the test on $IMG, the tree at $HEAD64 ($F), GPU 1, 5g, 4 cpus; the file: $T${ONE:+ (standalone: $ONE)}"
M=()
[ -n "${ONE:-}" ] && M=(-v "$ONE:/extra/test_hc_norm_form.py:ro")
timeout --foreground 900 docker run --rm --gpus "device=1" --cpus 4 --network none \
  --memory 5g --shm-size 4g \
  -v "$F:/src:ro" "${M[@]}" \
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
    python3 -c "from vllm.models.qwen4_exp.nvidia.ops import hc as h; print(\"the kernel object:\", type(h._hc_combine_norm_kernel).__name__, \"|\", h.__file__)"
    python3 -m pytest -p no:cacheprovider "$TEST" -q --no-header -rfEs --tb=short
  ' hc "$T" > "$LOG" 2>&1
rc=$?
say "rc=$rc :: $(grep -E '^cuda |^the kernel object|[0-9]+ passed|[0-9]+ failed|no tests ran' "$LOG" | tr '\n' ';' | cut -c1-260)"
grep -E '^(FAILED|ERROR) ' "$LOG" | cut -c1-200 | head -n 12 | while read -r l; do say "  $l"; done
say "log: $LOG; health after: $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
