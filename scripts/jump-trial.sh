#!/bin/bash
# jump-trial.sh - one unattended night on CT 101 for the base jump.
#
#   1. baseline arm on the running (old) stack: the A/B kit's arm plus the
#      turn and recall probes
#   2. stop it, boot jump/develop on the new image (run-qwen38fn-jump.sh),
#      wait until it serves, take its boot log
#   3. the same arm on the new stack
#   4. back to the old stack (run-qwen38fn.sh) until it serves, PLE warm
#
# The new stack serves only between the two marks: the trial measures, it
# does not switch production. KEEP_NEW=1 leaves it running when it came
# through its arm healthy (the user's call; rollback is ./run-qwen38fn.sh).
#
# usage (inside CT 101, detached: it must outlive the ssh it started from)
#   nohup bash /root/qwen38fn/runs/jump/scripts/jump-trial.sh >/dev/null 2>&1 &
# env
#   DRY=1         preflight and a tiny baseline arm only (plumbing, the
#                 server keeps serving); then exit
#   DEADLINE_MIN  hard budget from the start (default 210). Past it, or too
#                 close to it for the next phase, every phase is cut short
#                 and the old stack is restored
#   BOOT_TIMEOUT  seconds to wait for a serving stack (default 1500)
#   KEEP_NEW      1 = no restore when the new stack finished its arm
#   BASE_TAG      an earlier baseline arm to reuse (its tag in runs/mnbt-ab):
#                 phase 1 is skipped, for a retry of the boot after a failure
# Logs (in /root/qwen38fn/runs/jump/): trial.log (the narrative),
# trial.status (one line per mark; the last line is the verdict:
# RESTORED 200 … | KEPT … | DOWN …), trial-<stamp>.* (launch outputs, boot
# logs, compare, and copies of that run's trial.log / trial.status), and the
# arms themselves in runs/mnbt-ab/trial-*-{base,new}-*
set -u
RUN=/root/qwen38fn
J=$RUN/runs/jump
T=$RUN/tools
OUT=$RUN/runs/mnbt-ab
FORK=/root/src/vllm-jump/develop
IMAGE=vllm-jump-test:70b67cf8
mkdir -p "$J" "$OUT"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$J/trial.log
STATUS=$J/trial.status
DRY=${DRY:-0}
DEADLINE_MIN=${DEADLINE_MIN:-210}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
KEEP_NEW=${KEEP_NEW:-0}
BASE_TAG=${BASE_TAG:-}
BASE=trial-base-$STAMP
YML_OLD=$RUN/configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml
YML_NEW=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
# shellcheck disable=SC1091
source /root/.qwen38fn_env
START=$(date +%s)
DEADLINE=$(( START + DEADLINE_MIN * 60 ))
NEW_HEALTHY=0
NEW_ARM_DONE=0

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mark() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}

# 0 when /v1/models answers 200; gives up after $1 s, or a minute after the
# container stopped running.
wait_healthy() {
  local end=$(( $(date +%s) + $1 )) dead=0
  while [ "$(date +%s)" -lt "$end" ]; do
    [ "$(code)" = 200 ] && return 0
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) dead=0 ;;
      *) dead=$((dead + 1)); [ "$dead" -ge 6 ] && return 1 ;;
    esac
    sleep 10
  done
  return 1
}

arm_summary() {  # $1 = tag: the lines of an arm's log worth reading again
  grep -nE '^== battery|^rc=|Traceback|needle|PASS|FAIL|tok/s|cached_tokens|resident=' \
    "$OUT/$1.log" 2>/dev/null | cut -c1-200 | tail -n 40
}

arm() {  # $1 = tag, $2 = yml, $3 = sections, $4 = reps
  local tag=$1 yml=$2 sect=$3 reps=$4 budget t0
  budget=$(( DEADLINE - $(date +%s) - 1200 ))   # the restore keeps its 20 min
  [ "$budget" -gt 900 ] || { say "arm $tag skipped: $(left) min left"; return 1; }
  t0=$(date +%s)
  timeout --foreground "$budget" bash "$T/ab_run.sh" "$tag" "$yml" "$sect" "$reps"
  say "arm $tag rc=$? in $(( ($(date +%s) - t0) / 60 )) min"
  arm_summary "$tag" | while read -r l; do say "  $l"; done
  [ "$reps" -gt 1 ] || return 0
  t0=$(date +%s)
  timeout --foreground 900 python3 "$T/ab_turns.py" "$tag-turns" 40000 600 \
    > "$J/$tag-turns.out" 2>&1
  say "turns rc=$? in $(( ($(date +%s) - t0) / 60 )) min"; tail -n 14 "$J/$tag-turns.out" | cut -c1-200
  t0=$(date +%s)
  timeout --foreground 1500 python3 "$T/ab_recall.py" "$tag-recall" \
    > "$J/$tag-recall.out" 2>&1
  say "recall rc=$? in $(( ($(date +%s) - t0) / 60 )) min"; tail -n 14 "$J/$tag-recall.out" | cut -c1-200
}

boot_log() {  # $1 = where to keep the whole log
  docker logs qwen-intel > "$1" 2>&1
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

restore() {
  say "restore: back to the old stack ($(left) min left)"; mark "PHASE restore"
  docker logs qwen-intel > "$J/trial-new-$STAMP.dockerlog" 2>&1
  ( cd "$RUN" && bash run-qwen38fn.sh ) > "$J/trial-restore-$STAMP.launch.out" 2>&1 \
    || say "restore launch rc=$?: $(tail -n 3 "$J/trial-restore-$STAMP.launch.out" | cut -c1-160)"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "old stack back: HTTP 200"; mark "RESTORED 200"
    timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once \
      > "$J/trial-restore-$STAMP.warm.out" 2>&1
    say "PLE warm rc=$?: $(grep -E 'resident=' "$J/trial-restore-$STAMP.warm.out" | tail -n 1 | cut -c1-160)"
    mark "WARM $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$J/trial-restore-$STAMP.warm.out" | tail -n 1)"
    return 0
  fi
  say "restore: not healthy after the first launch, a second attempt"
  ( cd "$RUN" && docker rm -f qwen-intel 2>/dev/null; bash run-qwen38fn.sh ) \
    > "$J/trial-restore2-$STAMP.launch.out" 2>&1 || say "second launch rc=$?"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "old stack back on the second attempt: HTTP 200"; mark "RESTORED 200 (second attempt)"
  else
    say "DOWN: the old stack does not serve after two launches"
    mark "DOWN: old stack not healthy after two launches - needs a hand"
  fi
}

# ------------------------------------------------------------------ preflight
echo "trial $STAMP: deadline ${DEADLINE_MIN} min, boot timeout ${BOOT_TIMEOUT}s, keep_new=$KEEP_NEW dry=$DRY" > "$STATUS"
: > "$LOG"
# trial.status / trial.log describe the latest run; a copy per stamp survives the next one
trap 'cp -f "$STATUS" "$J/trial-$STAMP.status"; cp -f "$LOG" "$J/trial-$STAMP.log"' EXIT
say "preflight"
fail() { say "abort: $*"; mark "ABORT $*"; exit 1; }
[ -f "$YML_NEW" ] || fail "missing $YML_NEW"
[ -x "$RUN/run-qwen38fn-jump.sh" ] || fail "missing $RUN/run-qwen38fn-jump.sh"
[ -f "$RUN/run-qwen38fn.sh" ] || fail "missing $RUN/run-qwen38fn.sh"
docker image inspect "$IMAGE" > /dev/null 2>&1 || fail "image $IMAGE missing"
docker image inspect vllm-sm80:q38fn > /dev/null 2>&1 || fail "rollback image missing"
for f in ab_run.sh ab_turns.py ab_recall.py ab_compare.py; do
  [ -f "$T/$f" ] || fail "missing $T/$f (the A/B kit of the recipe repo's scripts/)"
done
[ -z "$(git -C "$FORK" status --porcelain)" ] || fail "$FORK is dirty"
git -C "$FORK" merge-base --is-ancestor jump/base HEAD || fail "$FORK does not descend from jump/base"
say "fork tree: $(git -C "$FORK" rev-parse --short=10 HEAD) ($(git -C "$FORK" branch --show-current))"
[ "$(code)" = 200 ] || fail "the old stack is not serving (no HTTP 200): not touching it"
say "old stack: $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel)"

if [ "$DRY" = 1 ]; then
  say "dry run: a tiny baseline arm, then exit"
  arm "smoke-trial-$STAMP" "$YML_OLD" "ladder,cold" 1
  say "dry run over: $(code) from the old stack"
  mark "DRY done"
  exit 0
fi

# ------------------------------------------------------- 1. baseline (old)
if [ -n "$BASE_TAG" ]; then
  BASE=$BASE_TAG
  [ -f "$OUT/$BASE.json" ] || fail "no baseline arm $OUT/$BASE.json to reuse"
  say "phase 1 skipped: reusing the baseline arm $BASE"
  mark "PHASE baseline skipped (reusing $BASE)"
else
  say "phase 1: baseline arm on the running stack"; mark "PHASE baseline"
  arm "$BASE" "$YML_OLD" "ladder,conc,cold,logprob,contention" 5 || {
    say "baseline arm not done: no trial without its baseline"; mark "ABORT baseline"; exit 1; }
fi
docker logs qwen-intel > "$J/trial-old-$STAMP.dockerlog" 2>&1

# ------------------------------------------------------------ 2. new boot
say "phase 2: stop the old stack, boot the new one ($(left) min left)"; mark "PHASE new-boot"
docker stop -t 30 qwen-intel; say "old stack stopped"
t0=$(date +%s)
( cd "$RUN" && bash run-qwen38fn-jump.sh ) > "$J/trial-new-$STAMP.launch.out" 2>&1
rc=$?
[ "$rc" = 0 ] || say "launch rc=$rc: $(tail -n 4 "$J/trial-new-$STAMP.launch.out" | cut -c1-200)"
if [ "$rc" = 0 ] && wait_healthy "$BOOT_TIMEOUT"; then
  say "new stack serving after $(( ($(date +%s) - t0) / 60 )) min"; mark "NEW healthy in $(( ($(date +%s) - t0) / 60 )) min"
  NEW_HEALTHY=1
else
  say "new stack did not come up in $BOOT_TIMEOUT s"; mark "NEW boot FAILED"
fi
boot_log "$J/trial-new-$STAMP.bootlog"
[ "$NEW_HEALTHY" = 1 ] || { restore; exit 1; }

# ------------------------------------------------------- 3. the same (new)
say "phase 3: the same arm on the new stack ($(left) min left)"; mark "PHASE new-arm"
if arm "trial-new-$STAMP" "$YML_NEW" "ladder,conc,cold,logprob,contention" 5; then
  NEW_ARM_DONE=1; mark "NEW arm done"
else
  mark "NEW arm not done"
fi

# --------------------------------------------------------------- 4. compare
say "phase 4: compare"; mark "PHASE compare"
python3 -I "$T/ab_compare.py" "$OUT/$BASE.json" "$OUT/trial-new-$STAMP.json" \
  > "$J/trial-compare-$STAMP.txt" 2>&1
say "compare rc=$? -> $J/trial-compare-$STAMP.txt"; head -n 45 "$J/trial-compare-$STAMP.txt" | cut -c1-200
for k in turns recall; do
  say "-- $k (base then new)"
  for f in "$J/$BASE-$k.out" "$J/trial-new-$STAMP-$k.out"; do
    [ -f "$f" ] || { say "  missing $f"; continue; }
    tail -n 12 "$f" | cut -c1-200 | while read -r l; do say "  $l"; done
  done
done

# --------------------------------------------------------------- 5. restore
if [ "$KEEP_NEW" = 1 ] && [ "$NEW_ARM_DONE" = 1 ] && [ "$(code)" = 200 ]; then
  say "KEEP_NEW=1: the new stack stays up; rollback is $RUN/run-qwen38fn.sh"
  mark "KEPT new stack serving (KEEP_NEW=1); rollback = ./run-qwen38fn.sh"
  exit 0
fi
restore
say "trial over in $(( ($(date +%s) - START) / 60 )) min"
mark "trial over in $(( ($(date +%s) - START) / 60 )) min"
