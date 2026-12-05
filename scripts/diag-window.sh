#!/bin/bash
# diag-window.sh - a short diagnostic window on the candidate stack, on CT 101.
# For the questions a server-down trial leaves behind: it stops the serving
# stack, boots the candidate, runs the probes, and puts the serving stack back
# (and warms the PLE table). Every way out after the stop restores the serving
# stack, a kill included.
#
#   1. preflight (as base-trial.sh)
#   2. stop the serving stack (its log is kept)
#   3. boot the candidate (NEW_LAUNCH), wait until it serves
#   4. probes, each one guarded: a failed probe is reported, the window goes on
#        hermes   - the deep check's hermes-style tool-call probe, through the
#                   parser (N answers) and raw through /v1/completions (the
#                   same prompt, so the model's own output is visible)
#        cache    - the deep check's cache section, twice
#        interl.  - a conversation continued after other big requests
#        logprob  - the battery's logprob gate (ab_run.sh, one rep)
#   5. back to the serving stack until it serves, PLE warm
#
# usage (inside CT 101, detached)
#   pct exec 101 -- bash -c 'NEW_BASE=... NEW_IMAGE=... NEW_FORK=... setsid nohup bash diag-window.sh >/dev/null 2>&1 </dev/null &'
# env: NEW_BASE, NEW_IMAGE, NEW_FORK (required); NEW_LAUNCH (candidate
#      launcher; default: the prod launcher), PROD_LAUNCH, YML, BOOT_TIMEOUT
# Logs (runs/jump-next/): diag-<stamp>.log (narrative), diag-<stamp>.status
# (marks; the last is the verdict), the probes' own outputs.
set -u
RUN=/root/qwen38fn
J=$RUN/runs/jump-next
T=$RUN/tools
P=$J/scripts/probes
NEW_BASE=${NEW_BASE:?}
NEW_IMAGE=${NEW_IMAGE:?}
NEW_FORK=${NEW_FORK:?}
PROD_LAUNCH=${PROD_LAUNCH:-run-qwen38fn-jump.sh}
NEW_LAUNCH=${NEW_LAUNCH:-$PROD_LAUNCH}
case "$NEW_LAUNCH" in /*) NL=$NEW_LAUNCH ;; *) NL=$RUN/$NEW_LAUNCH ;; esac
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$J/diag-$STAMP.log
STATUS=$J/diag-$STAMP.status
STOPPED=0
RESTORING=0
# shellcheck disable=SC1091
source /root/.qwen38fn_env

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mark() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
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

warm() {
  timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once > "$J/diag-restore-$STAMP.warm.out" 2>&1
  say "PLE warm rc=$?: $(grep -E 'resident=' "$J/diag-restore-$STAMP.warm.out" | tail -n 1 | cut -c1-160)"
}

restore() {
  say "restore: back to the serving stack"; mark "PHASE restore"
  docker logs qwen-intel > "$J/diag-new-$STAMP.dockerlog" 2>&1
  ( cd "$RUN" && bash "$PROD_LAUNCH" ) > "$J/diag-restore-$STAMP.launch.out" 2>&1 \
    || say "restore launch rc=$?: $(tail -n 3 "$J/diag-restore-$STAMP.launch.out" | cut -c1-160)"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back: HTTP 200"; mark "RESTORED 200"
    warm
    mark "WARM $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$J/diag-restore-$STAMP.warm.out" | tail -n 1)"
    return 0
  fi
  say "restore: not healthy after the first launch, a second attempt"
  ( cd "$RUN" && docker rm -f qwen-intel 2>/dev/null; bash "$PROD_LAUNCH" ) \
    > "$J/diag-restore2-$STAMP.launch.out" 2>&1 || say "second launch rc=$?"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back on the second attempt: HTTP 200"; mark "RESTORED 200 (second attempt)"
    warm
  else
    say "DOWN: the serving stack does not come back after two launches"
    mark "DOWN: serving stack not healthy after two launches - needs a hand"
  fi
}

echo "diag $STAMP: boot timeout ${BOOT_TIMEOUT}s" > "$STATUS"
: > "$LOG"
on_exit() {
  cp -f "$STATUS" "$J/diag-$STAMP.status" 2>/dev/null
  if [ "$STOPPED" = 1 ] && [ "$RESTORING" = 0 ] && [ "$(health)" != 200 ]; then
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
for f in hermes-probe.sh hermes-probe.py hermes-raw.sh hermes-raw.py interleave-probe.sh interleave-probe.py; do
  [ -f "$P/$f" ] || fail "missing $P/$f"
done
for f in jump-deepcheck.py ab_run.sh ab_compare.py; do [ -f "$T/$f" ] || fail "missing $T/$f"; done
[ -z "$(git -C "$NEW_FORK" status --porcelain)" ] || fail "$NEW_FORK is dirty"
git -C "$NEW_FORK" merge-base --is-ancestor "$NEW_BASE" HEAD || fail "$NEW_FORK does not descend from $NEW_BASE"
say "candidate tree: $(git -C "$NEW_FORK" rev-parse --short=10 HEAD) ($(git -C "$NEW_FORK" branch --show-current))"
say "serving stack: image $(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null), $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel 2>/dev/null)"
[ "$(code)" = 200 ] || fail "the serving stack is not serving (no HTTP 200): not touching it"
mark "PREFLIGHT ok"

say "stop the serving stack"; mark "PHASE stop"
docker logs qwen-intel > "$J/diag-before-$STAMP.dockerlog" 2>&1
docker stop -t 30 qwen-intel; STOPPED=1
sleep 5

say "boot the candidate ($(basename "$NL"))"; mark "PHASE new-boot"
t0=$(date +%s)
( cd "$RUN" && BASE="$NEW_BASE" IMAGE="$NEW_IMAGE" FORK="$NEW_FORK" CONFIG="$YML" \
  bash "$NL" ) > "$J/diag-new-$STAMP.launch.out" 2>&1
rc=$?
[ "$rc" = 0 ] || say "launch rc=$rc: $(tail -n 4 "$J/diag-new-$STAMP.launch.out" | cut -c1-200)"
if wait_healthy "$BOOT_TIMEOUT"; then
  say "candidate serving after $(( $(date +%s) - t0 )) s"; mark "NEW healthy in $(( $(date +%s) - t0 )) s"
else
  say "candidate did not come up in $BOOT_TIMEOUT s"; mark "NEW boot FAILED"
  restore; say "window over in $(( ($(date +%s) - t0) / 60 )) min"; exit 1
fi

probe() {  # $1 = name, rest = the command; its output is kept whole
  local name=$1; shift
  say "probe $name"
  ( "$@" ) > "$J/diag-$STAMP-$name.out" 2>&1
  local prc=$?
  say "probe $name rc=$prc -> diag-$STAMP-$name.out"
}
BASE_ARM=$RUN/runs/mnbt-ab/nextbase-20261205T085133Z.json
CAND_ARM=$RUN/runs/mnbt-ab/trial-new-20261205T101856Z.json
probe hermes bash "$P/hermes-probe.sh" cand "${HERMES_N:-120}"
grep -E "^==|^ +[0-9]+ x" "$J/diag-$STAMP-hermes.out" | cut -c1-160 | while read -r l; do say "  $l"; done
probe hermes-raw bash "$P/hermes-raw.sh" cand "${RAW_N:-200}"
grep -E "^==|^ +[0-9]+ x|e\.g\." "$J/diag-$STAMP-hermes-raw.out" | cut -c1-200 | while read -r l; do say "  $l"; done
for i in 1 2; do
  probe "cache$i" python3 -I "$T/jump-deepcheck.py" "diag$i-$STAMP" --skip api,tools,tools_more,notools,messages,ngram,depth
  grep -E "identical #|grown" "$J/diag-$STAMP-cache$i.out" | cut -c1-150 | while read -r l; do say "  [$i] $l"; done
done
probe interleave bash "$P/interleave-probe.sh" cand 11
grep -E "^ +turn|^ +--" "$J/diag-$STAMP-interleave.out" | cut -c1-150 | while read -r l; do say "  $l"; done
probe logprob bash "$T/ab_run.sh" "diag-lp-$STAMP" "$YML" logprob 1
say "  logprob gate, baseline arm -> this boot of the candidate:"
python3 -I "$T/ab_compare.py" "$BASE_ARM" "$RUN/runs/mnbt-ab/diag-lp-$STAMP.json" 2>&1 | sed -n '/LOGPROB/,/^$/p' | cut -c1-230 | while read -r l; do say "    $l"; done
say "  logprob gate, the trial's candidate boot -> this boot of the candidate (same stack):"
python3 -I "$T/ab_compare.py" "$CAND_ARM" "$RUN/runs/mnbt-ab/diag-lp-$STAMP.json" 2>&1 | sed -n '/LOGPROB/,/^$/p' | cut -c1-230 | while read -r l; do say "    $l"; done
mark "PROBES done"

restore
say "window over in $(( ($(date +%s) - t0) / 60 )) min"
mark "window over in $(( ($(date +%s) - t0) / 60 )) min"
