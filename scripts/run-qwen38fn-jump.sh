#!/usr/bin/env bash
# Launch the Qwen3.8-Flash-Next SM80 stack on the NEW base (jump/develop).
#
# In production since 2026-11-29; written for the cutover window of the base
# jump (runs/base-jump-prep-20261128.txt), before which the production
# launcher was run-qwen38fn.sh. Differences from it:
#   - image: the upstream nightly of main 70b67cf805 (here under the test
#     image's tag, which is that nightly plus a few test packages);
#   - fork tree: the worktree on jump/develop (27 fork files + 6 sampler files
#     of the #66792 trial, one bind each, over the image's own package), not
#     the 44 of the old base;
#   - vLLM lives under python3.14 in the new image;
#   - no PLE staging, no PLE prefill-checkpoint switch, no DFlash/SWA knobs:
#     upstream has the first two natively (engram-config.disk_offload in the
#     yml), and the DFlash lane is not carried;
#   - VLLM_PARSER_SKIP_WITHOUT_TOOLS=1 keeps the fork's behaviour for
#     requests that declare no tools (off by default on the new base).
#   - VLLM_MARLIN_MOE_CANONICAL_ORDER=1 (since 2026-11-30): the tokens of
#     every expert reach the Marlin MoE kernel in a canonical order, not in
#     the arrival order of moe_align_block_size, which made identical
#     requests differ from run to run (runs/nondeterminism-20261130.txt).
#   - the QSA indexer's metadata builder carries upstream #58449 (since
#     2026-11-30): the MTP drafter updates its QSA side-cache metadata in
#     place between draft steps instead of rebuilding it on the host.
#   - the HC up-projection + gate mix takes upstream #70750's fused small-M
#     kernel on sm80 for M <= 16 (since 2026-12-01): the kernel file, its
#     support check and the dispatch in hyperconnection.py are three more
#     binds (runs/hc-small-m-sm80-20261201.txt).
#   - the GDN causal conv multiplies in fp32 (since 2026-12-02): upstream #52905's
#     two lines in the Triton kernels, which rounded every product to bf16 before
#     the fp32 accumulation; one more bind (runs/gdn-conv-fp32-trial-20261202.txt).
#   - the PLE disk-offload reader gathers its rows from mappings of the shard
#     files (since 2026-12-03) instead of one read syscall per row: with the
#     pages in the page cache a step issues no syscall per row (34 % of every
#     prefill step was that loop); a cold shard keeps upstream's read-ahead
#     hint; one more bind (runs/ple-mmap-reader-20261203.txt).
#   - the CoW block copy merges dimensions in memory order (since
#     2026-12-04): one run per LBNHC page instead of 3,456, ~11.6 ->
#     0.19 ms per partial-hit copy; one more bind
#     (runs/cow-runs-20261204.txt).
#
# All serve args live in configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml; this
# script is only container plumbing and the env knobs that are not CLI args.
#
# Rollback: ./run-qwen38fn.sh (the old launcher, the old image and tree).
set -euo pipefail
NAME=${NAME:-qwen-intel}
PORT=${PORT:-8080}
CONFIG=${CONFIG:-$PWD/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}

# The image and the fork tree are a matched pair: the tree is a pure-Python
# overlay on the image's compiled objects, so it must descend from the exact
# upstream commit the image was built from.
BASE=${BASE:-70b67cf80585b671b57ea748232ff6c68e7ba4d7}
IMAGE=${IMAGE:-vllm-jump-test:70b67cf8}
FORK=${FORK:-/root/src/vllm-jump/develop}
[ -e "$FORK/vllm" ] || { echo "fork tree not found: $FORK/vllm" >&2; exit 1; }
# Fail fast rather than silently bind-mounting the wrong tree: a missing -v
# source becomes an empty dir inside the container and the boot crashes at
# import time.
[ -z "$(git -C "$FORK" status --porcelain)" ] || { echo "error: $FORK has uncommitted changes" >&2; exit 1; }
git -C "$FORK" merge-base --is-ancestor "$BASE" HEAD || {
  echo "error: $FORK does not descend from the image's base $BASE" >&2; exit 1; }

PP_PARTITION=${PP_PARTITION:-17,17,14}  # decoder layers per PP rank; 17,17,14 moves one layer off the last rank (target head+draft live there, it binds the KV pool by raw bytes)
QSA_CANONICAL=${QSA_CANONICAL:-1}  # 1 = QSA top-k tie fix (canonical set)
QSA_SORTED=${QSA_SORTED:-1}    # 1 = also sort selected blocks ascending
ROUTER_FP32=${ROUTER_FP32:-1}      # 1 = fp32 MoE router logits
MTP_PER_STREAM=${MTP_PER_STREAM:-0}  # 1 = per-stream MTP hidden norm
PP_INT8_HOP=${PP_INT8_HOP:-1}        # 1 = int8 PP handoff; A/B: PP_INT8_HOP=0 ./run-qwen38fn-jump.sh
MTP_DRAFT_HEAD=${MTP_DRAFT_HEAD:-1}  # 1 = W4A16 GPTQ-Marlin MTP draft lm_head; A/B: MTP_DRAFT_HEAD=0 ./run-qwen38fn-jump.sh
MIXED_PREFILL_CHUNK=${MIXED_PREFILL_CHUNK:-864}  # FN12 bounded prefill beside decodes, tokens per awaiting prompt per step; 0 = off
PARSER_SKIP_WITHOUT_TOOLS=${PARSER_SKIP_WITHOUT_TOOLS:-1}  # 1 = a request that declares no tools does not run the tool parser
MARLIN_ORDER=${MARLIN_ORDER:-1}      # 1 = canonical token order inside every expert for the Marlin MoE kernel (bit-reproducible temp=0); A/B: MARLIN_ORDER=0 ./run-qwen38fn-jump.sh
MODEL_DIR=${MODEL_DIR:-/home/models/qwen38fn-awq-g32}
DRAFT_HEAD_PATH=""
[ "$MTP_DRAFT_HEAD" = 1 ] && DRAFT_HEAD_PATH="/models/$(basename "$MODEL_DIR")/draft-lm-head-w4a16-g128.safetensors"

mkdir -p runs/triton-cache
D=$FORK/vllm
V=/usr/local/lib/python3.14/dist-packages/vllm

docker rm -f "$NAME" 2>/dev/null || true
rm -f /dev/shm/vllm_offload_*.mmap /dev/shm/psm_* /dev/shm/sem.mp-* 2>/dev/null || true   # stale shm from the previous kill
exec docker run -d --pull=never --name "$NAME" \
  --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "0.0.0.0:${PORT}:8000" \
  -v /home/models:/models:ro \
  -v /home/models/kv-disk:/kv-disk:rw \
  -v "$CONFIG:/opt/stack.yml:ro" \
  -v "$D/envs.py:$V/envs.py:ro" \
  -v "$D/config/speculative.py:$V/config/speculative.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/draft_head.py:$V/models/qwen4_exp/nvidia/draft_head.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/model.py:$V/models/qwen4_exp/nvidia/model.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/mtp.py:$V/models/qwen4_exp/nvidia/mtp.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/qsa_indexer.py:$V/models/qwen4_exp/nvidia/ops/qsa_indexer.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/qsa_topk_tiefix.py:$V/models/qwen4_exp/nvidia/ops/qsa_topk_tiefix.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/pp_hop.py:$V/models/qwen4_exp/nvidia/pp_hop.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/precision.py:$V/models/qwen4_exp/nvidia/precision.py:ro" \
  -v "$D/parser/abstract_parser.py:$V/parser/abstract_parser.py:ro" \
  -v "$D/parser/engine/parser_engine_config.py:$V/parser/engine/parser_engine_config.py:ro" \
  -v "$D/parser/engine/streaming_parser_engine.py:$V/parser/engine/streaming_parser_engine.py:ro" \
  -v "$D/parser/qwen3.py:$V/parser/qwen3.py:ro" \
  -v "$D/v1/core/block_pool.py:$V/v1/core/block_pool.py:ro" \
  -v "$D/v1/core/sched/scheduler.py:$V/v1/core/sched/scheduler.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/mtp/config.py:$V/v1/worker/gpu/spec_decode/mtp/config.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/mtp/speculator.py:$V/v1/worker/gpu/spec_decode/mtp/speculator.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/ngram/speculator.py:$V/v1/worker/gpu/spec_decode/ngram/speculator.py:ro" \
  -v "$D/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:$V/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:ro" \
  -v "$D/model_executor/layers/fused_moe/experts/marlin_moe.py:$V/model_executor/layers/fused_moe/experts/marlin_moe.py:ro" \
  -v "$D/models/qwen4_exp/common/qsa_indexer.py:$V/models/qwen4_exp/common/qsa_indexer.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/hyperconnection.py:$V/models/qwen4_exp/nvidia/hyperconnection.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ngram_embedding.py:$V/models/qwen4_exp/nvidia/ngram_embedding.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/hc.py:$V/models/qwen4_exp/nvidia/ops/hc.py:ro" \
  -v "$D/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py:$V/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py:ro" \
  -v "$D/model_executor/layers/mamba/ops/causal_conv1d.py:$V/model_executor/layers/mamba/ops/causal_conv1d.py:ro" \
  -v "$D/v1/worker/utils.py:$V/v1/worker/utils.py:ro" \
  -v "$D/v1/sample/ops/topk_topp_triton.py:$V/v1/sample/ops/topk_topp_triton.py:ro" \
  -v "$D/v1/sample/ops/topk_topp_sampler.py:$V/v1/sample/ops/topk_topp_sampler.py:ro" \
  -v "$D/v1/worker/gpu/model_runner.py:$V/v1/worker/gpu/model_runner.py:ro" \
  -v "$D/v1/worker/gpu/sample/sampler.py:$V/v1/worker/gpu/sample/sampler.py:ro" \
  -v "$D/v1/worker/gpu/sample/states.py:$V/v1/worker/gpu/sample/states.py:ro" \
  -v "$D/v1/watermarking/gpu_sampler.py:$V/v1/watermarking/gpu_sampler.py:ro" \
  -v "$PWD/runs/triton-cache:/root/.triton:rw" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e NCCL_P2P_DISABLE=1 -e NCCL_IB_DISABLE=1 -e NCCL_DEBUG=WARN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTORCH_NVML_BASED_CUDA_CHECK=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_PP_LAYER_PARTITION="$PP_PARTITION" \
  -e "VLLM_QWEN4_QSA_TOPK_CANONICAL=$QSA_CANONICAL" -e "VLLM_QWEN_QSA_TOPK_SORTED=$QSA_SORTED" \
  -e "VLLM_QWEN4_ROUTER_FP32=$ROUTER_FP32" -e "VLLM_QWEN4_MTP_PER_STREAM_NORM=$MTP_PER_STREAM" \
  -e "VLLM_QWEN4EXP_PP_INT8_HOP=$PP_INT8_HOP" \
  -e "VLLM_MTP_DRAFT_HEAD_PATH=$DRAFT_HEAD_PATH" \
  -e "VLLM_MIXED_PREFILL_CHUNK=$MIXED_PREFILL_CHUNK" \
  -e "VLLM_PARSER_SKIP_WITHOUT_TOOLS=$PARSER_SKIP_WITHOUT_TOOLS" \
  -e "VLLM_MARLIN_MOE_CANONICAL_ORDER=$MARLIN_ORDER" \
  -v "$PWD/configs/chat_template.jinja:/opt/chat_template.jinja:ro" \
  --entrypoint vllm "$IMAGE" \
  serve --config /opt/stack.yml
