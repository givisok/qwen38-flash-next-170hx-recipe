#!/bin/bash
# One microbench arm in a side container (CT101). usage: run_arm.sh <backend> <tag> [gemm_type]
# Never touches qwen-intel: own container name, no restart policy, one GPU,
# host-memory capped, read-only mounts of the bench dir and the fork's files.
set -u
B=$1; TAG=$2; GEMM=${3:-}
GPU=${HB_GPU:-1}
IMG=vllm-jump-test:70b67cf8
P=/usr/local/lib/python3.14/dist-packages/vllm
ENV=(-e VLLM_MARLIN_MOE_CANONICAL_ORDER=1 -e VLLM_LOGGING_LEVEL=INFO -e HB_OUT=/out/$TAG -e HB_TAG=$TAG)
[ -n "$GEMM" ] && ENV+=(-e VLLM_HUMMING_MOE_GEMM_TYPE=$GEMM)
mkdir -p /root/hb/out/$TAG
echo "=== $(date -u '+%F %T') UTC arm=$TAG backend=$B gemm=${GEMM:-auto} gpu=$GPU" | tee -a /root/hb/out/$TAG/run.log
nvidia-smi --query-gpu=index,power.draw,memory.used --format=csv,noheader | tee -a /root/hb/out/$TAG/run.log
docker run --rm --name "hb-$TAG" --network none --memory 6g --memory-swap 6g --cpus 4 --gpus "device=$GPU" \
  -v /root/hb:/bench:ro -v /root/hb/out:/out \
  -v /root/src/vllm-jump/develop/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py:$P/model_executor/layers/fused_moe/experts/marlin_moe.py:ro \
  -v /root/src/vllm-jump/develop/vllm/envs.py:$P/envs.py:ro \
  "${ENV[@]}" --entrypoint python3 "$IMG" -I /bench/hb_moe.py bench --backend "$B" 2>&1 | tee -a /root/hb/out/$TAG/run.log
RC=${PIPESTATUS[0]}
echo "=== rc=$RC $(date -u '+%F %T') UTC" | tee -a /root/hb/out/$TAG/run.log
nvidia-smi --query-gpu=index,power.draw,memory.used --format=csv,noheader | tee -a /root/hb/out/$TAG/run.log
exit $RC
