#!/bin/bash
# smt_side.sh - inside the test image beside the serving container, with CPUs
# 6, 7 and 24 bound to it (24 is 6's hyperthread sibling on this host, pairs
# X <-> X+18; the numbering is the host's, which docker inside CT 101 shares):
# the same tokenization pinned to cpu 6 with its sibling idle, with a busy
# loop on the sibling, and with a busy loop on cpu 7 - twice.
#   docker run --rm --network none --memory 4g --cpuset-cpus "6,7,24" \
#     -v /root/qwen38fn/runs/nd/ptc-gate:/extra:ro -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
#     --entrypoint bash vllm-jump-test:f8d35134 /extra/smt_side.sh
set -u
for round in 1 2; do
  echo "SM | round $round"
  for case in alone sibling_busy other_cpu_busy; do
    pid=""
    [ "$case" = sibling_busy ] && { taskset -c 24 bash -c 'while :; do :; done' & pid=$!; }
    [ "$case" = other_cpu_busy ] && { taskset -c 7 bash -c 'while :; do :; done' & pid=$!; }
    sleep 0.2
    taskset -c 6 python3 /extra/smt_side.py "$case" 2>&1 | grep -E "^SM \|"
    [ -n "$pid" ] && { kill "$pid"; wait "$pid" 2>/dev/null; }
  done
done
