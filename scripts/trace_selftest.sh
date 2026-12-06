#!/bin/bash
# trace_selftest.sh - debug_trace.py on a small GPU function, in a side
# container beside the serving container (no model, a few seconds):
#   1./2. two traces of a deterministic function are identical line by line
#   3. with VLLM_QWEN38_DEBUG_TRACE_DUMP the named operations leave their
#      tensors whole
#   4. a launch with a racy accumulation (index_add_ over duplicate rows)
#      shows up as differing checksums
#   5. a step with another token count is not traced
# GPU = the card of the container's (default 1, never the serving's first);
# DIR = the directory that holds debug_trace.py and trace_selftest.py.
set -u
GPU=${GPU:-1}; D=${DIR:-$(dirname "$(readlink -f "$0")")}
timeout 600 docker run --rm --gpus "device=$GPU" --cpus 4 --network none --memory 8g \
  -v "$D:/t:ro" -e PYTORCH_NVML_BASED_CUDA_CHECK=1 -e HF_HUB_OFFLINE=1 \
  --entrypoint bash "${IMG:-vllm-jump-test:f8d35134}" -c 'cd /tmp && python3 /t/trace_selftest.py' 2>&1 | grep -vE "^\s*$" | tail -25
