#!/usr/bin/env bash
# Launch the Qwen3.8-Flash-Next SM80 stack: an upstream nightly plus the fork.
#
# In production since 2026-11-29 on main 70b67cf805 (runs/base-jump-prep-
# 20261128.txt), since 2026-12-05 on main f8d35134 (runs/base-jump-next-
# 20261205.txt). What runs:
#   - image: vllm-jump-test:f8d35134, the upstream nightly of main f8d35134
#     plus a few test packages (docker/jump-test.Dockerfile);
#   - fork tree: the worktree /root/src/vllm-jump/develop-next on
#     jump/develop (the worktree /root/src/vllm-jump/next on jump/on-main
#     until 17:03 MSK that day, kept for rollback), the fork re-ported onto
#     that base
#     (29 .py files, one bind each over the image's own package). Nine files
#     of the old overlay are upstream's own by now (#66792's exact sampler,
#     the small-M HC kernel and its support check, common/qsa_indexer.py);
#     one is new (parser/qwen4.py).
#   - vLLM lives under python3.14 in the image;
#   - no PLE staging, no PLE prefill-checkpoint switch, no DFlash/SWA knobs:
#     upstream has the first two natively (engram-config.disk_offload in the
#     yml), and the DFlash lane is not carried;
#   - VLLM_PARSER_SKIP_WITHOUT_TOOLS=1 keeps the fork's behaviour for
#     requests that declare no tools (off by default upstream).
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
#   - the overlay list is read from git (since 2026-12-05): every .py the fork
#     changes under vllm/ against the image's base commit is bound, so a base
#     move cannot leave a new fork file unbound (the first base move onto
#     main f8d35134 added vllm/parser/qwen4.py to the fork).
#   - the tool parser takes a JSON body written as {"<tool>": {...}} - the
#     tool's name as the only key, its arguments as the object under it - as
#     a call to that tool (since 2026-12-05, jump/feat/parser-tool-key,
#     runs/parser-tool-key-20261205.txt): after a turn written that way the
#     model uses the spelling in a share of its answers that varies by boot,
#     and the call used to be dropped. The same change keeps a closing
#     </tool_call> the model spells out as text (not as its one token) out of
#     the JSON body, where it used to cut the streamed arguments, and takes
#     the spellings the model writes around such a body (the same evening):
#     a > glued to the name, the canonical body nested under the key, and
#     markup written into the call after the closed JSON object.
#   - the parser keeps, in a non-stream answer, the text a model writes after
#     a tool call and between two calls (since 2026-12-05, upstream PR #72084
#     taken before its merge as jump/feat/parser-trailing-content,
#     runs/parser-trailing-content-20261205.txt): the engine defers such text
#     for the next delta, and a non-stream answer has no next delta, so it
#     used to be dropped - streamed answers always had it. The fix is in the
#     engine's single-pass parse; three parser files ride along (inkling,
#     llama_json, plamo3: the same fix's per-parser hooks).
#   - on SM8x the HC up projection + gate mix takes the fused Triton kernel
#     from 32 tokens (since 2026-12-05, upstream #71906 taken before the base
#     move, jump/feat/hc-triton-sm8x, runs/hc-triton-sm8x-20261205.txt): all
#     prefill and the decode steps of 7+ requests; bitwise equal to the
#     unfused path on these cards (scripts/hc-triton-bench.sh), 19-31 us less
#     per call at 2048-8192 tokens in a CUDA graph, about 2 us in a captured
#     decode step. Up to 16 tokens the fork's own small-M kernel stays
#     (hc-small-m-sm80), 17-31 tokens run unfused.
#   - the API process keeps the token ids of a conversation's unchanged head
#     and tokenizes only the new tail (since 2026-12-06, jump/feat/
#     prefix-tokenization-cache, runs/prefix-tokenization-cache-20261206.txt):
#     VLLM_PREFIX_TOKENIZE_CACHE=1. A turn of a growing conversation used to
#     tokenize its whole history (146 of 206 ms at 77k tokens, 1.9 of 2.5 s at
#     1M); the first 400 hits of a boot and then every 500th are tokenized
#     again in full and compared, and on a difference the cache turns itself
#     off. A/B: PREFIX_TOKENIZE_CACHE=0 ./run-qwen38fn-jump.sh
#
# All serve args live in configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml; this
# script is only container plumbing and the env knobs that are not CLI args.
#
# Rollback (on the rig): runs/nd/run-qwen38fn-jump.prev-7a0af7b49f.sh is this
# launcher without the cache (FORK=/root/src/vllm-jump/prev-7a0af7b49f on
# jump/develop 7a0af7b49f);
# runs/nd/run-qwen38fn-jump.sh.before-hc-triton is this
# launcher without the Triton dispatch (FORK=/root/src/vllm-jump/prod-trailing
# on jump/prod-nonstream-text-20261205 acba59344a);
# runs/nd/run-qwen38fn-jump.sh.before-trailing-content
# is this launcher without the non-stream text and the dispatch (FORK=/root/src/vllm-jump/
# prod-toolkey2 on jump/prod-tool-key-spellings-20261205 a5313cee17);
# runs/nd/run-qwen38fn-jump.sh.before-tool-key is this launcher with the tree
# of the base move (FORK=/root/src/vllm-jump/next, no tool-key rule);
# runs/nd/run-qwen38fn-jump.sh.before-f8d35134 is the launcher as it was
# until 2026-12-05, with the image vllm-jump-test:70b67cf8 and the worktree
# /root/src/vllm-jump/develop on jump/develop-70b67cf8 9031ecf54f.
# All these trees and both images stay on the rig.
# scripts/switch-to.sh <launcher> <fallback> swaps the two and never leaves
# the rig down.
set -euo pipefail
NAME=${NAME:-qwen-intel}
PORT=${PORT:-8080}
CONFIG=${CONFIG:-$PWD/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}

# The image and the fork tree are a matched pair: the tree is a pure-Python
# overlay on the image's compiled objects, so it must descend from the exact
# upstream commit the image was built from.
BASE=${BASE:-f8d35134050854e7f3fabae9d16a070d98132e05}
IMAGE=${IMAGE:-vllm-jump-test:f8d35134}
FORK=${FORK:-/root/src/vllm-jump/develop-next}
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
PREFIX_TOKENIZE_CACHE=${PREFIX_TOKENIZE_CACHE:-1}  # 1 = the API process reuses the ids of an unchanged prompt head and tokenizes only the new tail; A/B: PREFIX_TOKENIZE_CACHE=0 ./run-qwen38fn-jump.sh
PREFIX_TOKENIZE_SELFCHECK_FIRST=${PREFIX_TOKENIZE_SELFCHECK_FIRST:-400}  # the hits of a boot that are tokenized again in full and compared: the first so many
PREFIX_TOKENIZE_SELFCHECK_EVERY=${PREFIX_TOKENIZE_SELFCHECK_EVERY:-500}  # ... then every so many
MODEL_DIR=${MODEL_DIR:-/home/models/qwen38fn-awq-g32}
DRAFT_HEAD_PATH=""
[ "$MTP_DRAFT_HEAD" = 1 ] && DRAFT_HEAD_PATH="/models/$(basename "$MODEL_DIR")/draft-lm-head-w4a16-g128.safetensors"

mkdir -p runs/triton-cache
V=/usr/local/lib/python3.14/dist-packages/vllm

# The overlay is read from git: every .py the fork changes under vllm/ against
# the image's base commit, one bind each over the image's own package. A
# written-out list goes stale on a base move, and then the image's stock copy
# of a new fork file is what runs.
mapfile -t OVERLAY < <(git -C "$FORK" diff --name-only --diff-filter=AM "$BASE" HEAD -- vllm | grep '\.py$')
[ "${#OVERLAY[@]}" -gt 0 ] || { echo "error: $FORK changes no .py under vllm/ against $BASE" >&2; exit 1; }
BINDS=()
for f in "${OVERLAY[@]}"; do
  [ -f "$FORK/$f" ] || { echo "error: overlay file is missing: $FORK/$f" >&2; exit 1; }
  BINDS+=(-v "$FORK/$f:$V/${f#vllm/}:ro")
done
echo "overlay: ${#OVERLAY[@]} files of $FORK over $IMAGE (base $BASE)"

docker rm -f "$NAME" 2>/dev/null || true
rm -f /dev/shm/vllm_offload_*.mmap /dev/shm/psm_* /dev/shm/sem.mp-* 2>/dev/null || true   # stale shm from the previous kill
exec docker run -d --pull=never --name "$NAME" \
  --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "0.0.0.0:${PORT}:8000" \
  -v /home/models:/models:ro \
  -v /home/models/kv-disk:/kv-disk:rw \
  -v "$CONFIG:/opt/stack.yml:ro" \
  "${BINDS[@]}" \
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
  -e "VLLM_PREFIX_TOKENIZE_CACHE=$PREFIX_TOKENIZE_CACHE" \
  -e "VLLM_PREFIX_TOKENIZE_CACHE_SELFCHECK_FIRST=$PREFIX_TOKENIZE_SELFCHECK_FIRST" \
  -e "VLLM_PREFIX_TOKENIZE_CACHE_SELFCHECK_EVERY=$PREFIX_TOKENIZE_SELFCHECK_EVERY" \
  -v "$PWD/configs/chat_template.jinja:/opt/chat_template.jinja:ro" \
  --entrypoint vllm "$IMAGE" \
  serve --config /opt/stack.yml
