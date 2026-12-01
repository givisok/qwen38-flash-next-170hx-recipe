#!/bin/bash
# #70750 sm80 microbench in a side container (CT101). usage: run_hc.sh <tag>   (GPU via HB_GPU, default 1)
set -u
TAG=$1; GPU=${HB_GPU:-1}
IMG=vllm-jump-test:70b67cf8
P=/usr/local/lib/python3.14/dist-packages/vllm
mkdir -p /root/hb2/out/$TAG
echo "=== $(date -u '+%F %T') UTC tag=$TAG gpu=$GPU" | tee -a /root/hb2/out/$TAG/run.log
docker run --rm --name "hc-$TAG" --network none --memory 4g --memory-swap 4g --cpus 4 --gpus "device=$GPU" \
  -v /root/hb2:/bench:ro -v /root/hb2/out:/out \
  -v /root/hb2/hc_up_gate_mix_small_m.py:$P/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py:ro \
  -v /root/src/vllm-jump/develop/vllm/envs.py:$P/envs.py:ro \
  -e HC_OUT=/out/$TAG/result.json -e HC_TAG=$TAG -e VLLM_LOGGING_LEVEL=WARNING \
  --entrypoint python3 "$IMG" -I /bench/hb_hc.py 2>&1 | tee -a /root/hb2/out/$TAG/run.log
RC=${PIPESTATUS[0]}
echo "=== rc=$RC $(date -u '+%F %T') UTC" | tee -a /root/hb2/out/$TAG/run.log
exit $RC
