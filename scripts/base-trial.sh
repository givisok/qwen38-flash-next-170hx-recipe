#!/bin/bash
# base-trial.sh - the server-down half of a base move, unattended, on CT 101.
# The baseline half is base-arm.sh on the stack that serves (take it first).
#
#   0. the two gates beside the serving stack, before anything is stopped:
#      the config check with its layer-type gate, and the target and the draft
#      model built without weights (about 45 s each) - on the candidate's
#      image, tree and the very yml (SKIP_GATES=1, GATES_ONLY=1)
#   1. preflight
#   2. stop the serving stack (its log is kept)
#   3. CPU suites in the candidate's test image: the stock tree at the new
#      base and the candidate tree, in parallel; failing test ids compared
#   4. GPU tests on the free GPUs: the candidate's kernel tests, the QSA
#      reference tests with the fork's tie fix on and off, the sampler tests
#   5. boot the candidate (NEW_IMAGE + NEW_FORK through run-qwen38fn-jump.sh),
#      wait until it serves, take its boot log
#   6. the whole measurement set on it (base-arm.sh)
#   7. compare against the baseline arm
#   8. back to the serving stack (PROD_LAUNCH with its default env) until it
#      serves, PLE warm
#
# The candidate serves only between the marks: the trial measures, it does
# not switch production. KEEP_NEW=1 leaves it running when it came through
# its arm healthy (the user's call). Every way out after step 2 restores the
# serving stack, a kill included.
#
# usage (inside CT 101, detached: it must outlive the ssh it started from)
#   pct exec 101 -- bash -c 'NEW_BASE=... NEW_IMAGE=... NEW_FORK=... BASE_TAG=... setsid nohup bash /root/qwen38fn/runs/jump-next/scripts/base-trial.sh >/dev/null 2>&1 < /dev/null &'
# env
#   NEW_BASE (required)  upstream commit the candidate image was built from
#   NEW_IMAGE (required) test image tag of the candidate
#   NEW_FORK (required)  clean worktree of the candidate tree
#   BASE_TAG             the baseline arm's tag (runs/mnbt-ab/<tag>.json);
#                        unset = take the baseline first, on the serving stack
#   STOCK                worktree of the plain new base (default stock-next)
#   YML                  serving config of both arms (default: production's)
#   PROD_LAUNCH          launcher that brings the serving stack back with its
#                        default env (default run-qwen38fn-jump.sh)
#   NEW_LAUNCH           launcher of the candidate (default: PROD_LAUNCH); an
#                        absolute path, or a name under /root/qwen38fn
#   DRY=1                preflight and a tiny baseline arm only; the serving
#                        stack keeps serving
#   DEADLINE_MIN         hard budget from the start (default 300)
#   BOOT_TIMEOUT         seconds to wait for a serving stack (default 1500)
#   DEAD_AFTER           the candidate's boot: the wait ends when the engine
#                        died this many times in its start-up (DEAD_LINE in the
#                        container's log; default 2, switch-to.sh's rule; 0 =
#                        wait to BOOT_TIMEOUT however it dies). Not the
#                        restore's wait: there a second launch follows the
#                        first, and its last word is the timeout's.
#   KEEP_NEW=1, SKIP_CPU=1, SKIP_GPU=1, SKIP_GATES=1, CPUS (per suite
#                        container, default 10)
#   GATES_ONLY=1         phase 0 beside the serving stack, then exit
#   SUITES_ONLY=1         phase 3 beside the serving stack, then exit
#   PARALLEL=0            with SUITES_ONLY=1: the CPU suites one container at
#                         a time (the stock tree, then the candidate) instead of
#                         both in parallel. Beside a serving stack whose PLE
#                         table is mlocked: the holder's guard counts every
#                         container's anon pages (scripts/ple_lock.py).
#   MEM                   passed to jump-test.sh: the memory limit of a suite
#                         container (default there: none).
#   J, S                  where the logs go (default runs/jump-next), and the
#                         directory of jump-test.sh (default runs/jump/scripts);
#                         the upstream watch sets both to its own directory.
#   AGAIN_ONLY=<regex>    with SUITES_ONLY=1: not the whole set but a second
#                         look - one tree (AGAIN_TREE = fork, the default, or
#                         stock), the suites whose name matches, one container
#                         at a time; logs <AGAIN_TAG or again-<stamp>>-<suite>.log;
#                         no comparison is written.
#   RESUME_DIR=<dir>    with SUITES_ONLY=1: <dir> holds earlier runs of the
#                         same day (<stamp>/suites/). A suite of the same side
#                         whose newest complete log is there is not run again:
#                         its log is taken as it is (the upstream watch: a run
#                         the server's traffic stopped goes on from where it
#                         stopped). Complete = pytest's last line in the log
#                         and nothing of a broken run.
# Logs (in runs/jump-next/): trial.log (the narrative), trial.status (one line
# per mark; the last is the verdict: RESTORED 200 … | KEPT … | DOWN …),
# trial-<stamp>.* (launch outputs, boot logs, compare, per-run copies),
# suites/<tag>-summary.txt, gpu-<tag>.log
set -u
RUN=/root/qwen38fn
J=${J:-$RUN/runs/jump-next}
T=$RUN/tools
S=${S:-$RUN/runs/jump/scripts}
SELF=$(dirname "$(readlink -f "$0")")
DEEP=$RUN/runs/jump/deep
OUT=$RUN/runs/mnbt-ab
NEW_BASE=${NEW_BASE:?}
NEW_IMAGE=${NEW_IMAGE:?}
NEW_FORK=${NEW_FORK:?}
STOCK=${STOCK:-/root/src/vllm-jump/stock-next}
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}
PROD_LAUNCH=${PROD_LAUNCH:-run-qwen38fn-jump.sh}
NEW_LAUNCH=${NEW_LAUNCH:-$PROD_LAUNCH}
case "$NEW_LAUNCH" in /*) NL=$NEW_LAUNCH ;; *) NL=$RUN/$NEW_LAUNCH ;; esac
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$J/trial.log
STATUS=$J/trial.status
DRY=${DRY:-0}
DEADLINE_MIN=${DEADLINE_MIN:-300}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
KEEP_NEW=${KEEP_NEW:-0}
SKIP_CPU=${SKIP_CPU:-0}
SKIP_GPU=${SKIP_GPU:-0}
SKIP_GATES=${SKIP_GATES:-0}
GATES_ONLY=${GATES_ONLY:-0}
DEAD_LINE=${DEAD_LINE:-Engine core initialization failed}
DEAD_AFTER=${DEAD_AFTER:-2}
CPUS=${CPUS:-10}
BASE_TAG=${BASE_TAG:-}
BASE=${BASE_TAG:-nextbase-$STAMP}
NEW=trial-new-$STAMP
START=$(date +%s)
DEADLINE=$(( START + DEADLINE_MIN * 60 ))
STOPPED=0
NEW_HEALTHY=0
NEW_ARM_DONE=0
# shellcheck disable=SC1091
source /root/.qwen38fn_env

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mark() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}

# 0 when /v1/models answers 200; gives up after $1 s, or a minute after the
# container stopped running. With $2 (the candidate's boot only): 2 as soon as
# the engine died in its start-up $2 times - switch-to.sh's dead-engine rule.
# A container that crash-loops is "running" again between its deaths, so
# without it the wait lasts to its end (2026-12-10: 16 deaths in 14 minutes,
# 13 of them waited for a candidate that could not boot).
deaths() { docker logs qwen-intel 2>&1 | grep -cF "$DEAD_LINE"; }
wait_healthy() {  # $1 = seconds, $2 = give up after this many engine deaths (default: never)
  local end=$(( $(date +%s) + $1 )) dead=0 after=${2:-0} n
  while [ "$(date +%s)" -lt "$end" ]; do
    [ "$(code)" = 200 ] && return 0
    if [ "$after" -gt 0 ]; then
      n=$(deaths)
      [ "$n" -ge "$after" ] && { say "the engine died in its start-up $n times: no more waiting"; return 2; }
    fi
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) dead=0 ;;
      *) dead=$((dead + 1)); [ "$dead" -ge 6 ] && return 1 ;;
    esac
    sleep 10
  done
  return 1
}

warm() {
  timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once > "$J/trial-restore-$STAMP.warm.out" 2>&1
  say "PLE warm rc=$?: $(grep -E 'resident=' "$J/trial-restore-$STAMP.warm.out" | tail -n 1 | cut -c1-160)"
}

restore() {
  say "restore: back to the serving stack ($(left) min left)"; mark "PHASE restore"
  docker logs qwen-intel > "$J/trial-new-$STAMP.dockerlog" 2>&1
  ( cd "$RUN" && bash "$PROD_LAUNCH" ) > "$J/trial-restore-$STAMP.launch.out" 2>&1 \
    || say "restore launch rc=$?: $(tail -n 3 "$J/trial-restore-$STAMP.launch.out" | cut -c1-160)"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back: HTTP 200"; mark "RESTORED 200"
    warm
    mark "WARM $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$J/trial-restore-$STAMP.warm.out" | tail -n 1)"
    return 0
  fi
  say "restore: not healthy after the first launch, a second attempt"
  ( cd "$RUN" && docker rm -f qwen-intel 2>/dev/null; bash "$PROD_LAUNCH" ) \
    > "$J/trial-restore2-$STAMP.launch.out" 2>&1 || say "second launch rc=$?"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back on the second attempt: HTTP 200"; mark "RESTORED 200 (second attempt)"
    warm
  else
    say "DOWN: the serving stack does not come back after two launches"
    mark "DOWN: serving stack not healthy after two launches - needs a hand"
  fi
}

boot_log() {  # $1 = where the whole log was kept
  local pat
  for pat in 'PP int8 handoff ACTIVE' 'router logits: FP32' 'canonical top-k active' \
    'FN12 mixed-step prefill cap' 'lm_head built as a W4A16' 'MTP draft head: loaded' \
    "ngram_lookup': True" 'DiskOffload|disk_offload|disk offload' 'kv cache group' \
    'GPU KV cache size|GPU KV cache' 'Unknown vLLM environment variable' \
    'JIT compilation during inference' 'Traceback' 'ERROR'; do
    say "  boot log: $(grep -cE "$pat" "$1") x /$pat/"
  done
  grep -E 'kv cache group|KV cache size|Maximum concurrency|block size|Traceback' "$1" \
    | head -n 14 | cut -c1-220 | while read -r l; do say "  boot log: $l"; done
  grep -n -A12 'Traceback' "$1" | head -n 40 | cut -c1-220 | while read -r l; do say "  $l"; done
}

# ---------------------------------------------------------------- the suites
FORK_CPU="tests/parser/test_parser_canaries.py tests/parser/test_tools_less_request.py tests/v1/core/prefix_cache/test_block_pool_promotion_guard.py tests/v1/core/prefix_cache/test_decode_resume_fine_hash_unit.py tests/v1/core/test_scheduler_mixed_prefill_chunk.py tests/models/qwen4_exp/test_precision.py tests/models/qwen4_exp/test_pp_hop.py tests/models/qwen4_exp/test_mtp_draft_weight_names.py tests/models/qwen4_exp/test_draft_head.py tests/models/qwen4_exp/test_marlin_moe_token_order.py tests/v1/spec_decode/test_ngram_mtp_config.py tests/models/qwen4_exp/test_ple.py"
# tests/v1/worker/test_utils.py runs on a GPU (phase 4): its Attention cases do not
# build on the CPU platform; tests/v1/sample/test_logprobs.py is engine-level and
# needs a small HF model the offline cache does not have (34 + 4 environment
# failures of the 2026-12-05 run, suites/fork-20261205T093550Z-fork.log).
SUITES=(
  "parser|tests/parser --ignore=tests/parser/mistral|0"
  "core-cache|tests/v1/core/test_prefix_caching.py tests/v1/core/prefix_cache tests/v1/core/test_prefix_replay.py tests/v1/core/test_single_type_kv_cache_manager.py tests/v1/core/test_kv_cache_utils.py tests/v1/core/test_mamba_align_chunk_split.py|0"
  "sched|tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py|0"
  "spec|tests/v1/spec_decode --ignore=tests/v1/spec_decode/test_max_len.py|0"
  "qwen4exp|tests/models/qwen4_exp --ignore=tests/models/qwen4_exp/test_qsa_prepare_amd.py --ignore=tests/models/qwen4_exp/test_qsa_amd.py --ignore=tests/models/qwen4_exp/test_hc_ops_amd.py --ignore=tests/models/qwen4_exp/test_hc_small_m_sm80.py|0"
  "config|tests/compile/test_config.py tests/models/test_qwen3_5_mtp_config.py|0"
  "fork|$FORK_CPU|0"
  "fork-interp|tests/models/qwen4_exp/test_qsa_topk_tiefix.py tests/v1/spec_decode/test_ngram_gpu.py tests/models/qwen4_exp/test_marlin_moe_token_order.py|1"
)
# pytest's own last line, undecorated with -q and with the wall clock in
# brackets ("18 failed, 291 passed in 362.29s (0:06:02)", "no tests ran in
# 0.00s"); and what marks a log of a suite that did not really run
SUMMARY_RE='^(=+ )?([0-9]+ [a-z]+.* |no tests ran )?in [0-9.]+s( \(0:?[0-9:]+\))?( =+)?$'
BROKEN_RE='^(=+ )?no tests ran|Interrupted:|INTERNALERROR|ImportError while loading test module|ERROR: (file or directory )?not found'
run_suites() {  # $1 = tree, $2 = tag, $3 = only the suites matching this regex
  local tree=$1 tag=$2 only=${3:-.} entry name args interp rc f done
  local L=$J/suites side=${tag%%-*}
  mkdir -p "$L"
  : > "$L/$tag-summary.txt"
  for entry in "${SUITES[@]}"; do
    IFS='|' read -r name args interp <<< "$entry"
    [[ "$name" =~ $only ]] || continue
    # RESUME_DIR: the newest complete log of this suite, of this side, from an
    # earlier run of the same day is taken as it is, and the suite is not run
    # again - only what an earlier run finished.
    done=""
    if [ -n "${RESUME_DIR:-}" ]; then
      for f in $(ls -t "$RESUME_DIR"/*/suites/"$side"-*-"$name".log 2>/dev/null); do
        [ "$(readlink -f "$f")" = "$(readlink -f "$L/$tag-$name.log")" ] && continue
        if grep -qE "$SUMMARY_RE" "$f" && ! grep -qE "$BROKEN_RE" "$f"; then done=$f; break; fi
      done
    fi
    if [ -n "$done" ]; then
      cp -f "$done" "$L/$tag-$name.log"
      echo "$name resumed :: $(tail -n 1 "$L/$tag-$name.log" | cut -c1-140)" >> "$L/$tag-summary.txt"
      say "  suites $tag/$name not run again: the log of an earlier run of the day is taken ($(basename "$done"))"
      continue
    fi
    if [ "$interp" = 1 ]; then export INTERP=1; else unset INTERP; fi
    # shellcheck disable=SC2086
    IMG="$NEW_IMAGE" CPUS="$CPUS" TMO=3000 HF_CACHE=$RUN/runs/jump/hf-cache \
      MODELS_DIR=/home/models bash "$S/jump-test.sh" "$tree" "$L/$tag-$name.log" $args \
      > "$L/$tag-$name.out" 2>&1
    rc=$?
    echo "$name rc=$rc :: $(tail -n 1 "$L/$tag-$name.log" 2>/dev/null | cut -c1-140)" >> "$L/$tag-summary.txt"
    say "  suites $tag/$name rc=$rc :: $(tail -n 1 "$L/$tag-$name.log" 2>/dev/null | cut -c1-140)"
  done
  cat "$L/$tag-summary.txt"
}

compare_suites() {
  python3 -I - "$J/suites" "$STAMP" <<'PY' > "$J/suites/compare-$STAMP.txt" 2>&1
import re, sys
from pathlib import Path
L, stamp = Path(sys.argv[1]), sys.argv[2]
names = ["parser", "core-cache", "sched", "spec", "qwen4exp", "config", "fork", "fork-interp"]
def ids(path):
    out = set()
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^(FAILED|ERROR) (\S+)", line)
        if m:
            out.add(m.group(2).rstrip(" -"))
    return out
def last(path):
    return path.read_text(errors="replace").splitlines()[-1][:110] if path.exists() and path.stat().st_size else "(no log)"
new_total = 0
for n in names:
    a, b = ids(L / f"stock-{stamp}-{n}.log"), ids(L / f"fork-{stamp}-{n}.log")
    only = sorted(b - a)
    new_total += len(only)
    print(f"== {n}\n   stock: {last(L / f'stock-{stamp}-{n}.log')}\n   fork : {last(L / f'fork-{stamp}-{n}.log')}")
    print(f"   failing ids only on the fork: {len(only)}; fixed by the fork: {len(a - b)}")
    for i in only[:40]:
        print(f"     NEW {i}")
print(f"TOTAL failing ids only on the fork: {new_total}")
PY
  say "suites compared -> suites/compare-$STAMP.txt"
  sed 's/^/  /' "$J/suites/compare-$STAMP.txt" | cut -c1-200 | while read -r l; do say "$l"; done
}

# ------------------------------------------------------------- GPU tests
HFC=${HF_CACHE:-$RUN/runs/jump/hf-cache}
GPT_ENV=()
gputest() {  # $1 tag, $2 tree, $3 gpu, $4 test target, rest: pytest args
  local tag=$1 tree=$2 gpu=$3 test=$4; shift 4
  timeout --foreground 2400 docker run --rm --gpus "device=$gpu" --cpus 8 --network none \
    --memory 48g --shm-size 16g \
    -v "$tree:/src:ro" \
    -v "$HFC:/hf/hub:ro" -e HF_HOME=/hf -v "${MODELS_DIR:-/home/models}:/models:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e PYTORCH_NVML_BASED_CUDA_CHECK=1 \
    -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache "${GPT_ENV[@]}" \
    --entrypoint bash "$NEW_IMAGE" -c '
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
      python3 -m pytest -p no:cacheprovider "$TEST" -q --no-header -rfEs --tb=short "$@"
    ' hc "$test" "$@" > "$J/gpu-$tag.log" 2>&1
  local rc=$?
  say "gpu[$gpu] $tag rc=$rc :: $(grep -E '^cuda |[0-9]+ passed|[0-9]+ failed|no tests ran' "$J/gpu-$tag.log" | tr '\n' ';' | cut -c1-220)"
  grep -E '^(FAILED|ERROR) ' "$J/gpu-$tag.log" | cut -c1-200 | head -n 12 | while read -r l; do say "  $l"; done
}

# ------------------------------------------------------------------ the gates
# Phase 0: what a boot does up to the weights, beside the serving stack, on
# the candidate's image, tree and the very yml - the config check with its
# layer-type gate, then the target and the draft model built without weights
# (scripts/jump-config-check.py, scripts/jump-modelcheck.py, next to this
# script). A refusal here costs a minute; the same refusal after the stop cost
# 36 minutes on 2026-12-10 (the yml's layer_types bridge, a spelling the new
# base does not take: the engine config built, the model did not). The tree is
# mounted as the launcher mounts it - the image's package with the tree's files
# over it - because the nightly images carry Python files the tree has not.
# The VLLM_* variables of the serving container go in: the launcher of the
# candidate is the launcher of production, as a rule.
gate() {  # $1 = name, $2 = script next to this one, $3 = the container's memory
  local rc
  timeout --foreground 900 docker run --rm --gpus "device=${SELF_GPU:-1}" --network none \
    --memory "$3" --cpus 8 --env-file "$J/trial-gates-$STAMP.env" \
    -v "$NEW_FORK:/src:ro" -v "${MODELS_DIR:-/home/models}:/models:ro" \
    -v "$YML:/extra/stack.yml:ro" -v "$SELF/$2:/extra/$2:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
    --entrypoint bash "$NEW_IMAGE" -c '
      set -e
      P=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").origin)")
      D=$(dirname "$P")
      mkdir -p /work && cp -a "$D" /work/
      tar -C /src/vllm --exclude=.git -cf - . | tar -C /work/vllm -xf -
      cd /work; export PYTHONPATH=/work
      python3 /extra/'"$2"' /extra/stack.yml
    ' > "$J/trial-gate-$1-$STAMP.log" 2>&1 < /dev/null
  rc=$?
  say "gate $1 rc=$rc :: $(grep -E 'layer types|LAYER-TYPE|MODEL BUILT|Error|error' "$J/trial-gate-$1-$STAMP.log" \
    | cut -c1-200 | tail -n 6 | tr '\n' ';')"
  return $rc
}
run_gates() {  # 0 when both hold; the caller aborts the trial otherwise
  local env=$J/trial-gates-$STAMP.env a b
  for f in jump-config-check.py jump-modelcheck.py; do
    [ -f "$SELF/$f" ] || { say "the gates: $SELF/$f is missing (carry it next to base-trial.sh, or SKIP_GATES=1 by name)"; return 1; }
  done
  say "phase 0: the two gates beside the serving stack"; mark "PHASE gates"
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen-intel 2>/dev/null \
    | grep -E '^VLLM_[A-Z0-9_]+=' | grep -vE '^VLLM_(ENABLE_CUDA|CUDA_|BUILD_|IMAGE_TAG|USAGE)' \
    | awk 'length($0) < 120' > "$env"
  chmod 600 "$env"
  gate config jump-config-check.py 4g; a=$?
  gate model jump-modelcheck.py 6g; b=$?
  rm -f "$env"
  say "gates: config rc=$a, model rc=$b"
  [ "$a" = 0 ] && [ "$b" = 0 ]
}
phase_gates() {  # phase 0 of the server-down run; 1 = the trial aborts here
  if [ "$SKIP_GATES" = 1 ]; then
    say "phase 0 skipped (SKIP_GATES=1)"
  else
    run_gates || { mark "GATES failed"; return 1; }
    mark "GATES ok"
  fi
  [ "$GATES_ONLY" != 1 ] && return 0
  say "gates only: the serving stack keeps serving ($(health) from /health)"
  mark "GATES_ONLY done"
  exit 0
}

# ------------------------------------------------------------------ preflight
mkdir -p "$J"
echo "trial $STAMP: deadline ${DEADLINE_MIN} min, boot timeout ${BOOT_TIMEOUT}s, keep_new=$KEEP_NEW dry=$DRY" > "$STATUS"
: > "$LOG"
RESTORING=0
on_exit() {
  cp -f "$STATUS" "$J/trial-$STAMP.status"; cp -f "$LOG" "$J/trial-$STAMP.log"
  if [ "$STOPPED" = 1 ] && [ "$RESTORING" = 0 ] && [ "$KEEP_NEW" != 1 ] && [ "$(health)" != 200 ]; then
    RESTORING=1; say "exit with the serving stack down: restoring"; restore
  fi
}
trap on_exit EXIT
say "preflight"
fail() { say "abort: $*"; mark "ABORT $*"; exit 1; }
[ -f "$YML" ] || fail "missing $YML"
[ -x "$RUN/$PROD_LAUNCH" ] || fail "missing $RUN/$PROD_LAUNCH"
[ -x "$NL" ] || fail "missing candidate launcher $NL"
docker image inspect "$NEW_IMAGE" > /dev/null 2>&1 || fail "image $NEW_IMAGE missing"
PROD_IMAGE=$(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null) || PROD_IMAGE=
say "serving stack: image ${PROD_IMAGE:-?}, $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel 2>/dev/null)"
for f in ab_run.sh ab_turns.py ab_recall.py ab_compare.py sd_bench.py jump-deepcheck.py deep_logprob.py; do
  [ -f "$T/$f" ] || fail "missing $T/$f"
done
for f in jump-deepcheck.sh deep-logprob.sh jump-test.sh; do
  [ -f "$S/$f" ] || fail "missing $S/$f"
done
[ -z "$(git -C "$NEW_FORK" status --porcelain)" ] || fail "$NEW_FORK is dirty"
git -C "$NEW_FORK" merge-base --is-ancestor "$NEW_BASE" HEAD || fail "$NEW_FORK does not descend from $NEW_BASE"
say "candidate tree: $(git -C "$NEW_FORK" rev-parse --short=10 HEAD) ($(git -C "$NEW_FORK" branch --show-current)), $(git -C "$NEW_FORK" diff --shortstat "$NEW_BASE" HEAD | sed 's/^ *//')"
[ "$(code)" = 200 ] || fail "the serving stack is not serving (no HTTP 200): not touching it"
mark "PREFLIGHT ok"

if [ "$DRY" = 1 ]; then
  say "dry run: a tiny baseline arm, then exit"
  timeout --foreground 1200 bash "$T/ab_run.sh" "smoke-trial-$STAMP" "$YML" "ladder,cold" 1
  say "dry run over: $(code) from the serving stack"
  mark "DRY done"
  exit 0
fi

# SELFCHECK=1: the two container paths of phases 3 and 4 once each, beside the
# serving stack (a small GPU test on SELF_GPU, default 1), then exit.
if [ "${SELFCHECK:-0}" = 1 ]; then
  say "selfcheck: one GPU test container and two CPU suites; the serving stack keeps serving"
  gputest "selfcheck-$STAMP-pp-hop" "$NEW_FORK" "${SELF_GPU:-1}" tests/models/qwen4_exp/test_pp_hop.py
  gputest "selfcheck-$STAMP-tiefix" "$NEW_FORK" "${SELF_GPU:-1}" tests/models/qwen4_exp/test_qsa_topk_tiefix.py
  GPT_ENV=(-e VLLM_QWEN4_QSA_TOPK_CANONICAL=1 -e VLLM_QWEN_QSA_TOPK_SORTED=1)
  gputest "selfcheck-$STAMP-qsa" "$NEW_FORK" "${SELF_GPU:-1}" tests/models/qwen4_exp/test_qsa_reference.py -k "not int64"
  run_suites "$NEW_FORK" "selfcheck-$STAMP" '^(config|fork-interp)$'
  mark "SELFCHECK done"
  exit 0
fi

# SUITES_ONLY=1: phase 3 beside the serving stack (CPU containers only), so
# the server-down run needs SKIP_CPU=1; then exit.
if [ "${SUITES_ONLY:-0}" = 1 ]; then
  PARALLEL=${PARALLEL:-1}
  if [ -n "${AGAIN_ONLY:-}" ]; then
    # the upstream watch's second look: one tree, the suites whose name matches
    # the regex, one container at a time - a failure that does not repeat is not
    # the port's (2026-12-05: the parser suite's 10 failing ids, 0 on the rerun)
    case "${AGAIN_TREE:-fork}" in
      fork) atree=$NEW_FORK ;;
      stock) atree=$STOCK ;;
      *) fail "AGAIN_TREE must be fork or stock (got $AGAIN_TREE)" ;;
    esac
    atag=${AGAIN_TAG:-again-$STAMP}
    mark "PHASE again (the tree $atree, the suites matching $AGAIN_ONLY, one container at a time)"
    say "suites once more: the tree $atree, the suites matching $AGAIN_ONLY, one container at a time"
    run_suites "$atree" "$atag" "$AGAIN_ONLY" > "$J/suites-again-$STAMP.out" 2>&1
    say "suites run once more: $(tail -n 1 "$J/suites/$atag-summary.txt" 2>/dev/null | cut -c1-200)"
    mark "AGAIN done: $(tail -n 1 "$J/suites/$atag-summary.txt" 2>/dev/null | cut -c1-200)"
    exit 0
  fi
  mark "PHASE suites (beside the serving stack, parallel=$PARALLEL)"
  t0=$(date +%s)
  if [ "$PARALLEL" = 0 ]; then
    say "suites only: the stock tree, then the candidate, one container at a time, beside the serving stack"
    run_suites "$STOCK" "stock-$STAMP" > "$J/suites-stock-$STAMP.out" 2>&1
    run_suites "$NEW_FORK" "fork-$STAMP" > "$J/suites-fork-$STAMP.out" 2>&1
  else
    say "suites only: stock and candidate trees in parallel, beside the serving stack"
    run_suites "$STOCK" "stock-$STAMP" > "$J/suites-stock-$STAMP.out" 2>&1 &
    p1=$!
    run_suites "$NEW_FORK" "fork-$STAMP" > "$J/suites-fork-$STAMP.out" 2>&1 &
    p2=$!
    wait "$p1"; wait "$p2"
  fi
  say "suites done in $(( ($(date +%s) - t0) / 60 )) min"
  compare_suites
  mark "SUITES done in $(( ($(date +%s) - t0) / 60 )) min: $(tail -n 1 "$J/suites/compare-$STAMP.txt")"
  exit 0
fi

# ---------------------------------------------------------- 0. the two gates
phase_gates || fail "the gates did not pass: the candidate is not booted, the serving stack untouched"

# ------------------------------------------------------- 1. baseline (serving)
if [ -n "$BASE_TAG" ]; then
  [ -f "$OUT/$BASE.json" ] || fail "no baseline arm $OUT/$BASE.json to reuse"
  say "phase 1 skipped: reusing the baseline arm $BASE"; mark "PHASE baseline skipped (reusing $BASE)"
else
  say "phase 1: the measurement set on the serving stack"; mark "PHASE baseline"
  bash "$J/scripts/base-arm.sh" "$BASE" | while read -r l; do say "  $l"; done
  [ -f "$OUT/$BASE.done" ] || { say "baseline arm not done: no trial without its baseline"; mark "ABORT baseline"; exit 1; }
fi

# ------------------------------------------------------------ 2. stop
say "phase 2: stop the serving stack ($(left) min left)"; mark "PHASE stop"
docker logs qwen-intel > "$J/trial-before-$STAMP.dockerlog" 2>&1
docker stop -t 30 qwen-intel; STOPPED=1
say "serving stack stopped"
sleep 5

# ------------------------------------------------- 3. CPU suites (no server)
if [ "$SKIP_CPU" = 1 ]; then
  say "phase 3 skipped (SKIP_CPU=1)"
else
  say "phase 3: CPU suites, stock and candidate trees in parallel"; mark "PHASE suites"
  t0=$(date +%s)
  run_suites "$STOCK" "stock-$STAMP" > "$J/suites-stock-$STAMP.out" 2>&1 &
  p1=$!
  run_suites "$NEW_FORK" "fork-$STAMP" > "$J/suites-fork-$STAMP.out" 2>&1 &
  p2=$!
  wait "$p1"; wait "$p2"
  say "suites done in $(( ($(date +%s) - t0) / 60 )) min"
  compare_suites
  mark "SUITES done in $(( ($(date +%s) - t0) / 60 )) min: $(tail -n 1 "$J/suites/compare-$STAMP.txt")"
fi

# --------------------------------------------------- 4. GPU tests (no server)
if [ "$SKIP_GPU" = 1 ]; then
  say "phase 4 skipped (SKIP_GPU=1)"
else
  say "phase 4: GPU tests on the free GPUs"; mark "PHASE gpu"
  t0=$(date +%s)
  touch "$J/.gpu-start-$STAMP"
  (
    GPT_ENV=(-e VLLM_QWEN4_QSA_TOPK_CANONICAL=1 -e VLLM_QWEN_QSA_TOPK_SORTED=1)
    gputest fork-qsa-ref-tiefix-on "$NEW_FORK" 1 tests/models/qwen4_exp/test_qsa_reference.py
    gputest fork-hc-small-m-sm80 "$NEW_FORK" 1 tests/models/qwen4_exp/test_hc_small_m_sm80.py
    gputest fork-qsa-tiefix "$NEW_FORK" 1 tests/models/qwen4_exp/test_qsa_topk_tiefix.py
    gputest fork-marlin-order "$NEW_FORK" 1 tests/models/qwen4_exp/test_marlin_moe_token_order.py
  ) > "$J/gpu-streamA-$STAMP.out" 2>&1 &
  a=$!
  (
    GPT_ENV=(-e VLLM_QWEN4_QSA_TOPK_CANONICAL=1 -e VLLM_QWEN_QSA_TOPK_SORTED=1)
    gputest fork-draft-head "$NEW_FORK" 0 tests/models/qwen4_exp/test_draft_head.py
    gputest fork-pp-hop "$NEW_FORK" 0 tests/models/qwen4_exp/test_pp_hop.py
    gputest fork-ple "$NEW_FORK" 0 tests/models/qwen4_exp/test_ple.py
    gputest fork-worker-utils "$NEW_FORK" 0 tests/v1/worker/test_utils.py
    gputest fork-conv1d "$NEW_FORK" 0 tests/kernels/mamba/test_causal_conv1d.py
    gputest fork-hc-ops "$NEW_FORK" 0 tests/models/qwen4_exp/test_hc_ops.py
  ) > "$J/gpu-streamB-$STAMP.out" 2>&1 &
  b=$!
  (
    GPT_ENV=()
    gputest stock-qsa-ref "$STOCK" 2 tests/models/qwen4_exp/test_qsa_reference.py
    gputest stock-hc-ops "$STOCK" 2 tests/models/qwen4_exp/test_hc_ops.py
    gputest stock-qsa-prepare "$STOCK" 2 tests/models/qwen4_exp/test_qsa_prepare.py
    gputest stock-topk-topp "$STOCK" 2 tests/v1/sample/test_topk_topp_sampler.py
    gputest stock-conv1d "$STOCK" 2 tests/kernels/mamba/test_causal_conv1d.py
    gputest fork-qsa-ref-tiefix-off "$NEW_FORK" 2 tests/models/qwen4_exp/test_qsa_reference.py
  ) > "$J/gpu-streamC-$STAMP.out" 2>&1 &
  c=$!
  wait "$a"; wait "$b"; wait "$c"
  grep -hE '^20[0-9-]+T' "$J/gpu-streamA-$STAMP.out" "$J/gpu-streamB-$STAMP.out" "$J/gpu-streamC-$STAMP.out" | cut -c1-240 | while read -r l; do say "${l#*Z }"; done
  say "GPU tests done in $(( ($(date +%s) - t0) / 60 )) min"
  mark "GPU tests done: $(find "$J" -maxdepth 1 -name 'gpu-*.log' -newer "$J/.gpu-start-$STAMP" -exec grep -lE '[1-9][0-9]* (failed|error)' {} + | wc -l) logs with failures (of this phase)"
fi

# ------------------------------------------------------------ 5. new boot
say "phase 5: boot the candidate ($(left) min left)"; mark "PHASE new-boot"
t0=$(date +%s)
( cd "$RUN" && BASE="$NEW_BASE" IMAGE="$NEW_IMAGE" FORK="$NEW_FORK" CONFIG="$YML" \
  bash "$NL" ) > "$J/trial-new-$STAMP.launch.out" 2>&1
rc=$?
[ "$rc" = 0 ] || say "launch rc=$rc: $(tail -n 4 "$J/trial-new-$STAMP.launch.out" | cut -c1-200)"
w=1
if [ "$rc" = 0 ]; then wait_healthy "$BOOT_TIMEOUT" "$DEAD_AFTER"; w=$?; fi
if [ "$w" = 0 ]; then
  say "candidate serving after $(( $(date +%s) - t0 )) s"; mark "NEW healthy in $(( $(date +%s) - t0 )) s"
  NEW_HEALTHY=1
else
  [ "$w" = 2 ] && say "candidate's engine died in its start-up: not waited for to the end of BOOT_TIMEOUT"
  say "candidate did not come up in $BOOT_TIMEOUT s"; mark "NEW boot FAILED"
fi
docker logs qwen-intel > "$J/trial-new-$STAMP.bootlog" 2>&1
boot_log "$J/trial-new-$STAMP.bootlog"
[ "$NEW_HEALTHY" = 1 ] || { restore; say "trial over in $(( ($(date +%s) - START) / 60 )) min"; exit 1; }

# ------------------------------------------------ 6. the same on the candidate
say "phase 6: the measurement set on the candidate ($(left) min left)"; mark "PHASE new-arm"
if [ "$(left)" -gt 75 ]; then
  bash "$J/scripts/base-arm.sh" "$NEW" | while read -r l; do say "  $l"; done
  if [ -f "$OUT/$NEW.done" ]; then NEW_ARM_DONE=1; mark "NEW arm done"; else mark "NEW arm not done"; fi
else
  say "not enough budget left for the arm: skipped"; mark "NEW arm skipped (budget)"
fi

# --------------------------------------------------------------- 7. compare
say "phase 7: compare"; mark "PHASE compare"
C=$J/trial-compare-$STAMP.txt
{
  echo "#### ab_compare: $BASE -> $NEW"
  python3 -I "$T/ab_compare.py" "$OUT/$BASE.json" "$OUT/$NEW.json" 2>&1 | head -n 60
  for k in turns recall sd8; do
    echo; echo "#### $k (baseline, then candidate)"
    for f in "$J/$BASE-$k.out" "$J/$NEW-$k.out"; do
      [ -f "$f" ] && { echo "-- $f"; tail -n 16 "$f" | cut -c1-200; }
    done
  done
  if [ -f "$DEEP/$BASE-deep.json" ] && [ -f "$DEEP/$NEW-deep.json" ]; then
    echo; echo "#### deep check"
    python3 -I "$T/jump-deepcheck.py" --compare "$DEEP/$BASE-deep.json" "$DEEP/$NEW-deep.json" 2>&1 | head -n 120
  fi
  for pair in "noise-baseline:$BASE-lp-code1:$BASE-lp-code2:code" \
              "noise-candidate:$NEW-lp-code1:$NEW-lp-code2:code" \
              "baseline-vs-candidate:$BASE-lp-code1:$NEW-lp-code1:code" \
              "prose:$BASE-lp-prose:$NEW-lp-prose:prose" \
              "russian:$BASE-lp-ru:$NEW-lp-ru:ru"; do
    IFS=: read -r name a b corp <<< "$pair"
    [ -f "$DEEP/$a.corpus-$corp.bin" ] && [ -f "$DEEP/$b.corpus-$corp.bin" ] || continue
    echo; echo "#### deep logprobs: $name"
    python3 -I "$T/deep_logprob.py" --compare "$DEEP/$a.corpus-$corp.bin" "$DEEP/$b.corpus-$corp.bin" 2>&1 | head -n 60
  done
} > "$C" 2>&1
say "compare -> $C ($(wc -l < "$C") lines)"
head -n 60 "$C" | cut -c1-200 | while read -r l; do say "  $l"; done

# --------------------------------------------------------------- 8. restore
if [ "$KEEP_NEW" = 1 ] && [ "$NEW_ARM_DONE" = 1 ] && [ "$(code)" = 200 ]; then
  say "KEEP_NEW=1: the candidate stays up; rollback is $RUN/$PROD_LAUNCH"
  mark "KEPT candidate serving (KEEP_NEW=1); rollback = ./$PROD_LAUNCH"
  exit 0
fi
restore
say "trial over in $(( ($(date +%s) - START) / 60 )) min"
mark "trial over in $(( ($(date +%s) - START) / 60 )) min"
