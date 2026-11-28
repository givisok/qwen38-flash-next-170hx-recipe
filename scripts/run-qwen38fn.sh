#!/usr/bin/env bash
# Launch the Qwen3.8-Flash-Next SM80 stack.
#
# Default: stock pinned nightly image + the fork's patched files bind-mounted.
# $FORK's checkout must sit on q38fn/stack (the 7d0b4e57 lineage + stack patches +
# fs-tier LRU capacity cap). For a self-contained image: docker build -t
# vllm-sm80:q38fn . ; then IMAGE=vllm-sm80:q38fn ./run-qwen38fn.sh
#
# All serve args live in configs/intel-1m-fp8-ssmbf16.yml; this script is
# only container plumbing + the env knobs that aren't CLI args.
set -euo pipefail
NAME=${NAME:-qwen-intel}
PORT=${PORT:-8080}
CONFIG=${CONFIG:-$PWD/configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml}  # prod = MTP-4 + ngram_lookup 12/16 since 2026-11-11 (+25% echo, -3% no-match solo; revert: awq-1m-fp8-ssmbf16-mtp4.yml); dflash k5 lane: SPEC_MODE=dflash

# Base image and fork tree are a matched pair: the stack is a pure-Python
# overlay on the pinned nightly's compiled objects, so the fork checkout must
# descend from a lineage based on that exact upstream commit — any other base
# fails deep in its import chain.
BASE=${BASE:-7d0b4e57aac4c4323225b0eee9ae960ce75ffffe}
IMAGE=${IMAGE:-vllm-sm80:q38fn}   # local self-built image; nightly tag is not present in this docker
FORK=${FORK:-$HOME/src/vllm-sm80}
REQUIRED_REV=${REQUIRED_REV:-q38fn/stack}   # lineage that must be an ancestor of the fork checkout
case "$IMAGE" in
  *"$BASE"*) ;;
  *) echo "warn: IMAGE does not contain base $BASE — mismatched pair will not boot" >&2 ;;
esac
[ -e "$FORK/vllm" ] || { echo "fork tree not found: $FORK/vllm (is the jj workspace checked out?)" >&2; exit 1; }
# Fail fast rather than silently bind-mounting the wrong fork rev: a missing
# -v source becomes an empty dir inside the container and the boot crashes at
# import time. warn-only if jj itself can't evaluate; abort on definite mismatch.
verify_rev() {
  local out
  if out=$(jj -R "$FORK" log --no-pager --ignore-working-copy -r "::@ & $1" -T 'commit_id' 2>&1); then
    [ -n "$out" ] && return 0
    echo "error: fork checkout not descended from $1 (fix: jj -R $FORK edit q38fn/stack)" >&2; return 1
  fi
  echo "warn: could not verify fork revision with jj ($out) — continuing unverified" >&2
}
verify_rev "$REQUIRED_REV" || exit 1
verify_rev "$BASE" || exit 1
PLE_PREFILL_CKPT=${PLE_PREFILL_CKPT:-1}  # PLE internal prefill checkpoints (upstream #61601 port): one-step incremental prefills; 0 = off (old split behavior)
PP_PARTITION=${PP_PARTITION:-17,17,14}  # decoder layers per PP rank; 17,17,14 moves one layer off the last rank (target head+draft live there, it binds the KV pool by raw bytes); rollback: PP_PARTITION=17,16,15
PLE_STAGED=${PLE_STAGED:-1}   # 1 = shard-direct preadv PLE (default; needs no .bin)
PLE_MMAP=${PLE_MMAP:-0}       # 1 = legacy assembled-.bin mmap path (reference only)
PLE_ZERO=${PLE_ZERO:-0}
QSA_CANONICAL=${QSA_CANONICAL:-1}  # 1 = QSA top-k tie fix (canonical set)
QSA_SORTED=${QSA_SORTED:-1}    # 1 = also sort selected blocks ascending
ROUTER_FP32=${ROUTER_FP32:-1}      # 1 = fp32 MoE router logits (Morrowmake port)
MTP_PER_STREAM=${MTP_PER_STREAM:-0}  # 1 = per-stream MTP hidden norm (Morrowmake port)
SPEC_MODE=${SPEC_MODE:-mtp}  # prod = MTP-4 @ 0.95 (back since 2026-11-02 night); dflash k5 (full-1M, k-sched): SPEC_MODE=dflash
SWA_BLOCK_CAP=${SWA_BLOCK_CAP:-432}
SWA_NO_PREFIX_CACHE=${SWA_NO_PREFIX_CACHE:-1}  # 1 = draft SWA group opts out of prefix caching (keeps fine-grained hits for the target); 0 = stock   # dflash draft SWA block tokens: 5 layers x 432 x 4096B == GDN group page (8.85MB) so the pool bytes-per-block stays at the GDN level; 0 = off         # dflash = inco.ai DFlash2 (default; A/B won) | mtp = checkpoint MTP-3
PP_INT8_HOP=${PP_INT8_HOP:-1}        # 1 = int8 PP handoff (g4bwy patch 0006 port); A/B: PP_INT8_HOP=0 ./run-qwen38fn.sh
MTP_DRAFT_HEAD=${MTP_DRAFT_HEAD:-1}  # 1 = W4A16 GPTQ-Marlin MTP draft lm_head (AlexBrandes 14457f89 port); A/B: MTP_DRAFT_HEAD=0 ./run-qwen38fn.sh
MIXED_PREFILL_CHUNK=${MIXED_PREFILL_CHUNK:-864}  # FN12 bounded prefill beside decodes (AlexBrandes 31208d20 port), tokens per awaiting prompt per step; 0 = off; <block 1728 takes the sub-block path
MODEL_DIR=${MODEL_DIR:-/home/models/qwen38fn-awq-g32}
DRAFT_HEAD_PATH=""
[ "$MTP_DRAFT_HEAD" = 1 ] && DRAFT_HEAD_PATH="/models/$(basename "$MODEL_DIR")/draft-lm-head-w4a16-g128.safetensors"

# Speculative lane: dflash selects its own stack yml (drafter + k-schedule).
if [ "$SPEC_MODE" = "dflash" ]; then
  CONFIG="$PWD/configs/awq-1m-fp8-ssmbf16-dflash.yml"
fi

mkdir -p runs/triton-cache
D=$FORK/vllm
V=/usr/local/lib/python3.12/dist-packages/vllm

docker rm -f "$NAME" 2>/dev/null || true
rm -f /dev/shm/vllm_offload_*.mmap /dev/shm/psm_* /dev/shm/sem.mp-* 2>/dev/null || true   # stale shm from the previous kill
exec docker run -d --pull=never --name "$NAME" \
  --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "0.0.0.0:${PORT}:8000" \
  -v /home/models:/models:ro \
  -v /home/models/kv-disk:/kv-disk:rw \
  -v "$CONFIG:/opt/stack.yml:ro" \
  -v "$D/platforms/interface.py:$V/platforms/interface.py:ro" \
  -v "$D/config/speculative.py:$V/config/speculative.py:ro" \
  -v "$D/model_executor/models/config.py:$V/model_executor/models/config.py:ro" \
  -v "$D/models/qwen4_exp/common/ngram_embedding.py:$V/models/qwen4_exp/common/ngram_embedding.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/model.py:$V/models/qwen4_exp/nvidia/model.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ngram_embedding.py:$V/models/qwen4_exp/nvidia/ngram_embedding.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/model_state.py:$V/models/qwen4_exp/nvidia/model_state.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ple_preadv.py:$V/models/qwen4_exp/nvidia/ple_preadv.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/qsa.py:$V/models/qwen4_exp/nvidia/qsa.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/indexer_qsa.py:$V/models/qwen4_exp/nvidia/indexer_qsa.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/mtp.py:$V/models/qwen4_exp/nvidia/mtp.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/qsa.py:$V/models/qwen4_exp/nvidia/ops/qsa.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/qsa_prepare.py:$V/models/qwen4_exp/nvidia/ops/qsa_prepare.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/qsa_indexer.py:$V/models/qwen4_exp/nvidia/ops/qsa_indexer.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/qsa_topk_tiefix.py:$V/models/qwen4_exp/nvidia/ops/qsa_topk_tiefix.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/precision.py:$V/models/qwen4_exp/nvidia/precision.py:ro" \
  -v "$D/v1/worker/gpu/model_runner.py:$V/v1/worker/gpu/model_runner.py:ro" \
  -v "$D/v1/worker/utils.py:$V/v1/worker/utils.py:ro" \
  -v "$D/v1/ple_offload:$V/v1/ple_offload:ro" \
  -v "$D/v1/spec_decode/llm_base_proposer.py:$V/v1/spec_decode/llm_base_proposer.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/dflash/speculator.py:$V/v1/worker/gpu/spec_decode/dflash/speculator.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/eagle/utils.py:$V/v1/worker/gpu/spec_decode/eagle/utils.py:ro" \
  -v "$D/config/vllm.py:$V/config/vllm.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/__init__.py:$V/v1/worker/gpu/spec_decode/__init__.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/mtp/speculator.py:$V/v1/worker/gpu/spec_decode/mtp/speculator.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/ngram/speculator.py:$V/v1/worker/gpu/spec_decode/ngram/speculator.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:$V/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:ro" \
  -v "$D/v1/core/kv_cache_utils.py:$V/v1/core/kv_cache_utils.py:ro" \
  -v "$D/v1/core/kv_cache_coordinator.py:$V/v1/core/kv_cache_coordinator.py:ro" \
  -v "$D/v1/core/block_pool.py:$V/v1/core/block_pool.py:ro" \
  -v "$D/v1/core/single_type_kv_cache_manager.py:$V/v1/core/single_type_kv_cache_manager.py:ro" \
  -v "$D/model_executor/layers/attention/attention.py:$V/model_executor/layers/attention/attention.py:ro" \
  -v "$D/v1/core/sched/scheduler.py:$V/v1/core/sched/scheduler.py:ro" \
  -v "$D/v1/kv_offload/tiering/fs/manager.py:$V/v1/kv_offload/tiering/fs/manager.py:ro" \
  -v "$D/v1/kv_offload/tiering/spec.py:$V/v1/kv_offload/tiering/spec.py:ro" \
  -v "$D/v1/kv_offload/cpu/spec.py:$V/v1/kv_offload/cpu/spec.py:ro" \
  -v "$PWD/runs/triton-cache:/root/.triton:rw" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e NCCL_P2P_DISABLE=1 -e NCCL_IB_DISABLE=1 -e NCCL_DEBUG=WARN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTORCH_NVML_BASED_CUDA_CHECK=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_PP_LAYER_PARTITION="$PP_PARTITION" \
  -e "VLLM_PLE_MMAP=$PLE_MMAP" -e "VLLM_PLE_STAGED=$PLE_STAGED" -e VLLM_PLE_SYNC=1 \
  -e "VLLM_QWEN4_QSA_TOPK_CANONICAL=$QSA_CANONICAL" -e "VLLM_QWEN_QSA_TOPK_SORTED=$QSA_SORTED" \
  -e "VLLM_QWEN4_ROUTER_FP32=$ROUTER_FP32" -e "VLLM_QWEN4_MTP_PER_STREAM_NORM=$MTP_PER_STREAM" \
  -e "VLLM_QWEN4EXP_PP_INT8_HOP=$PP_INT8_HOP" \
  -e "VLLM_MTP_DRAFT_HEAD_PATH=$DRAFT_HEAD_PATH" \
  -e "VLLM_MIXED_PREFILL_CHUNK=$MIXED_PREFILL_CHUNK" \
  -e "VLLM_SWA_BLOCK_CAP=$SWA_BLOCK_CAP" \
  -e "VLLM_SWA_NO_PREFIX_CACHE=$SWA_NO_PREFIX_CACHE" \
  -e "VLLM_PLE_PREFILL_CHECKPOINT=$PLE_PREFILL_CKPT" \
  -v "$D/models/qwen4_exp/nvidia/ple_layer.py:$V/models/qwen4_exp/nvidia/ple_layer.py:ro" \
  -v "$D/v1/attention/backends/short_conv_attn.py:$V/v1/attention/backends/short_conv_attn.py:ro" \
  -v "$D/model_executor/layers/mamba/checkpoint.py:$V/model_executor/layers/mamba/checkpoint.py:ro" \
  -v "$D/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:$V/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro" \
  -v "$D/parser/qwen3.py:$V/parser/qwen3.py:ro" \
  -v "$D/parser/abstract_parser.py:$V/parser/abstract_parser.py:ro" \
  -v "$D/parser/engine/parser_engine_config.py:$V/parser/engine/parser_engine_config.py:ro" \
  -v "$D/parser/engine/streaming_parser_engine.py:$V/parser/engine/streaming_parser_engine.py:ro" \
  -v "$PWD/configs/chat_template.jinja:/opt/chat_template.jinja:ro" \
  -e "QWEN4EXP_PLE_MODEL_DIR=/models/$(basename "$MODEL_DIR")" \
  --entrypoint vllm "$IMAGE" \
  serve --config /opt/stack.yml
