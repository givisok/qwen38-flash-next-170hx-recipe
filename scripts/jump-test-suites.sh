#!/bin/bash
# jump-test-suites.sh <tree> <tag> - run the base-jump test suites on one
# source tree through jump-test.sh and write <logs>/<tag>-summary.txt plus one
# log per suite. Run the same suites on the stock tree (the baseline) and on
# every jump/* branch, and compare the failing test ids.
#
# env LOGS       where the logs go (default /home/givis/Projects/vllm/jump/logs)
# env HF_CACHE   huggingface_hub cache for the tokenizer-dependent tests
#                (optional; see jump-test.sh)
# env MODELS_DIR the models directory, for the fork's canary battery (optional)
# env CPUS       cpu quota of a container (default 8)
# env SUITES     the suites to run (default: all)
#
# Suites that only fail for want of network are narrowed here, so that the
# baseline is green: the parser suite without tests/parser/mistral (its
# tokenizers are not in the offline cache), spec_decode without test_max_len
# (asks for an attention-backend list the CPU platform lacks), qwen4_exp
# without its *_amd.py modules (they import AMD kernels at module level).
set -u
HERE=$(dirname "$(realpath "$0")")
T=$HERE/jump-test.sh
TREE=$(realpath "${1:?tree}") || exit 2
TAG=${2:?tag}
L=${LOGS:-/home/givis/Projects/vllm/jump/logs}
export HF_CACHE=${HF_CACHE-}
export MODELS_DIR=${MODELS_DIR-}
export CPUS=${CPUS:-8}
mkdir -p "$L"
: > "$L/$TAG-summary.txt"
for k in ${SUITES:-parser core-cache sched spec qwen4exp config fork fork-interp}; do
  case $k in
    parser)    A="tests/parser --ignore=tests/parser/mistral" ;;
    core-cache) A="tests/v1/core/test_prefix_caching.py tests/v1/core/prefix_cache tests/v1/core/test_prefix_replay.py tests/v1/core/test_single_type_kv_cache_manager.py tests/v1/core/test_kv_cache_utils.py tests/v1/core/test_mamba_align_chunk_split.py" ;;
    sched)     A="tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py" ;;
    spec)      A="tests/v1/spec_decode --ignore=tests/v1/spec_decode/test_max_len.py" ;;
    qwen4exp)  A="tests/models/qwen4_exp --ignore=tests/models/qwen4_exp/test_qsa_prepare_amd.py --ignore=tests/models/qwen4_exp/test_qsa_amd.py --ignore=tests/models/qwen4_exp/test_hc_ops_amd.py" ;;
    config)    A="tests/compile/test_config.py tests/models/test_qwen3_5_mtp_config.py" ;;
    # the fork's own tests (no GPU needed); absent on the stock tree
    fork)      A="tests/parser/test_parser_canaries.py tests/parser/test_tools_less_request.py tests/v1/core/prefix_cache/test_block_pool_promotion_guard.py tests/v1/core/prefix_cache/test_decode_resume_fine_hash_unit.py tests/v1/core/test_scheduler_mixed_prefill_chunk.py tests/models/qwen4_exp/test_precision.py tests/models/qwen4_exp/test_pp_hop.py tests/models/qwen4_exp/test_mtp_draft_weight_names.py tests/models/qwen4_exp/test_draft_head.py tests/models/qwen4_exp/test_marlin_moe_token_order.py tests/v1/spec_decode/test_ngram_mtp_config.py" ;;
    # their Triton kernels, through the interpreter on CPU (the token-order
    # file: its kernel tests need a GPU or the interpreter)
    fork-interp) A="tests/models/qwen4_exp/test_qsa_topk_tiefix.py tests/v1/spec_decode/test_ngram_gpu.py tests/models/qwen4_exp/test_marlin_moe_token_order.py" ;;
    *)         A="$k" ;;
  esac
  [ "$k" = fork-interp ] && export INTERP=1 || unset INTERP
  $T "$TREE" "$L/$TAG-$k.log" $A > "$L/$TAG-$k.out" 2>&1
  rc=$?
  echo "$k rc=$rc :: $(tail -n 1 "$L/$TAG-$k.log" 2>/dev/null | cut -c1-140)" >> "$L/$TAG-summary.txt"
done
cat "$L/$TAG-summary.txt"
