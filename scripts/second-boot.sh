#!/bin/bash
# second-boot.sh - a second server-down phase after a trial: the serving stack
# is stopped, the candidate is booted once more with another config, probed,
# and the serving stack is brought back. Written for the dense-retention
# candidate of 2026-12-10 (the trial's candidate was retention 0), with the
# live test of base-trial.sh's dead-engine rule in front: one boot with a
# config the candidate is known to refuse, where the wait for health must end
# with 2 long before its timeout.
#
# It speaks base-trial.sh's marks (second-boot.status): the guard of the
# trial, scripts/trial-guard.sh with ST=<D>/second-boot.status, sees KEPT when
# the second boot serves and RESTORED / trial over at the end; start it before
# this script, with DRIVER_CMD pointing at this script's name.
#
# env
#   D (required)          the trial's directory: logs, marks
#   NEW_BASE, NEW_IMAGE, NEW_FORK (required)  as for base-trial.sh
#   YML2 (required)       the serving config of the second boot
#   PROD_IMAGE (required) the image tag of the serving stack
#   BASE_TRIAL            base-trial.sh whose wait_healthy and deaths run here
#                         (default: next to this script)
#   NEG_YML               a config the candidate refuses at its construction:
#                         the negative boot (empty = none)
#   NEG_TIMEOUT           seconds the negative boot's wait may take (300)
#   PROD_REFS             after the restore: the references on production (the
#                         four probes of a window, scripts/prod-refs.sh next
#                         to this script); empty = none (the mock tests)
#   PROBES                the probes on the second boot: one shell line each,
#                         run in order, each with its own output file; a
#                         failed one is reported and the phase goes on
#   PROBE_BUDGET          seconds for all the probes together (600)
#   TAG                   the probes' tag (second-<stamp>)
#   BOOT_TIMEOUT (1500), PROD_LAUNCH, NEW_LAUNCH, DRY=1 (the checks and the
#   plan, nothing touched)
# Every way out after the stop restores the serving stack, a kill included.
set -u
RUN=/root/qwen38fn
HERE=$(dirname "$(readlink -f "$0")")
D=${D:?set D to the trial directory}
BASE_TRIAL=${BASE_TRIAL:-$HERE/base-trial.sh}
NEW_BASE=${NEW_BASE:?}
NEW_IMAGE=${NEW_IMAGE:?}
NEW_FORK=${NEW_FORK:?}
YML2=${YML2:?set YML2 to the config of the second boot}
PROD_IMAGE=${PROD_IMAGE:?set PROD_IMAGE to the image tag of the serving stack}
PROD_LAUNCH=${PROD_LAUNCH:-run-qwen38fn-jump.sh}
NEW_LAUNCH=${NEW_LAUNCH:-$PROD_LAUNCH}
case "$NEW_LAUNCH" in /*) NL=$NEW_LAUNCH ;; *) NL=$RUN/$NEW_LAUNCH ;; esac
NEG_YML=${NEG_YML:-}
NEG_TIMEOUT=${NEG_TIMEOUT:-300}
PROBES=${PROBES:-}
PROBE_BUDGET=${PROBE_BUDGET:-600}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
DRY=${DRY:-0}
T=$RUN/tools
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
TAG=${TAG:-second-$STAMP}
ST=$D/second-boot.status
LOG=$D/second-boot.log
START=$(date +%s)
STOPPED=0
RESTORING=0
OVER=0
# shellcheck disable=SC1091
source /root/.qwen38fn_env

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mark() { echo "$(date -u +%FT%TZ) $*" >> "$ST"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}
image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
eval "$(awk '/^DEAD_LINE=/' "$BASE_TRIAL")"
eval "$(awk '/^DEAD_AFTER=/' "$BASE_TRIAL")"
eval "$(awk '/^deaths\(\) \{/,/^\}/' "$BASE_TRIAL")"
eval "$(awk '/^wait_healthy\(\) \{/,/^\}/' "$BASE_TRIAL")"
declare -F wait_healthy > /dev/null && [ -n "${DEAD_LINE:-}" ] || { echo "wait_healthy was not read from $BASE_TRIAL"; exit 2; }

warm() {
  timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once > "$D/second-restore-$STAMP.warm.out" 2>&1
  say "PLE warm rc=$?: $(grep -E 'resident=' "$D/second-restore-$STAMP.warm.out" | tail -n 1 | cut -c1-160)"
}
restore() {
  RESTORING=1
  say "restore: back to the serving stack ($(( ($(date +%s) - START) / 60 )) min in)"; mark "PHASE restore"
  docker logs qwen-intel > "$D/second-last-$STAMP.dockerlog" 2>&1
  ( cd "$RUN" && bash "$PROD_LAUNCH" ) > "$D/second-restore-$STAMP.launch.out" 2>&1 \
    || say "restore launch rc=$?: $(tail -n 3 "$D/second-restore-$STAMP.launch.out" | cut -c1-160)"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back: HTTP 200"; mark "RESTORED 200"
    warm
    mark "WARM $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$D/second-restore-$STAMP.warm.out" | tail -n 1)"
    return 0
  fi
  say "restore: not healthy after the first launch, a second attempt"
  ( cd "$RUN" && docker rm -f qwen-intel 2>/dev/null; bash "$PROD_LAUNCH" ) \
    > "$D/second-restore2-$STAMP.launch.out" 2>&1 || say "second launch rc=$?"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back on the second attempt: HTTP 200"; mark "RESTORED 200 (second attempt)"
    warm
  else
    say "DOWN: the serving stack does not come back after two launches"
    mark "DOWN: serving stack not healthy after two launches - needs a hand"
  fi
}
over() {  # the last words
  OVER=1
  say "second boot over in $(( ($(date +%s) - START) / 60 )) min"
  mark "trial over in $(( ($(date +%s) - START) / 60 )) min"
}
on_exit() {
  cp -f "$ST" "$D/second-boot-$STAMP.status" 2>/dev/null
  if [ "$STOPPED" = 1 ] && [ "$RESTORING" = 0 ] && [ "$OVER" = 0 ] && [ "$(health)" != 200 ]; then
    say "exit with the serving stack down: restoring"; restore; over
  fi
}
trap on_exit EXIT

# ------------------------------------------------------------------ preflight
echo "second boot $STAMP: $NEG_YML -> $YML2 on $NEW_IMAGE" > "$ST"
: > "$LOG"
fail() { say "abort: $*"; mark "ABORT $*"; exit 1; }
[ -f "$BASE_TRIAL" ] || fail "missing $BASE_TRIAL"
[ -f "$YML2" ] || fail "missing $YML2"
[ -z "$NEG_YML" ] || [ -f "$NEG_YML" ] || fail "missing $NEG_YML"
[ -x "$RUN/$PROD_LAUNCH" ] || fail "missing $RUN/$PROD_LAUNCH"
[ -x "$NL" ] || fail "missing candidate launcher $NL"
[ -f "$T/ple-autowarm.sh" ] || fail "missing $T/ple-autowarm.sh"
docker image inspect "$NEW_IMAGE" > /dev/null 2>&1 || fail "image $NEW_IMAGE missing"
[ -z "$(git -C "$NEW_FORK" status --porcelain)" ] || fail "$NEW_FORK is dirty"
[ "$(health)" = 200 ] && [ "$(code)" = 200 ] || fail "the serving stack is not serving: not touching it"
[ "$(image)" = "$PROD_IMAGE" ] || fail "the serving stack is $(image), not $PROD_IMAGE"
say "serving stack: image $PROD_IMAGE, $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel)"
say "candidate tree: $(git -C "$NEW_FORK" rev-parse --short=10 HEAD), clean; base $NEW_BASE"
[ "$(git -C "$NEW_FORK" merge-base --is-ancestor "$NEW_BASE" HEAD && echo yes)" = yes ] || fail "$NEW_FORK does not descend from $NEW_BASE"
if [ "$DRY" = 1 ]; then
  say "dry run: stop; $( [ -n "$NEG_YML" ] && echo "the negative boot with $(basename "$NEG_YML") (the wait ends at $DEAD_AFTER deaths, $NEG_TIMEOUT s at most);" ) the second boot with $(basename "$YML2"); $(echo "$PROBES" | /usr/bin/grep -c .) probes; restore. Nothing touched."
  mark "DRY done"
  exit 0
fi
pgrep -f "trial-guard.sh" > /dev/null || fail "no guard runs (scripts/trial-guard.sh with ST=$ST): not stopping anything"

# ------------------------------------------------------------- the negative boot
if [ -n "$NEG_YML" ]; then
  say "phase 1: stop the serving stack; the negative boot (the dead-engine rule, live)"
  mark "PHASE stop"
  docker logs qwen-intel > "$D/second-before-$STAMP.dockerlog" 2>&1
  docker stop -t 30 qwen-intel; STOPPED=1
  say "serving stack stopped"
  sleep 5
  mark "PHASE negative-boot"
  ( cd "$RUN" && BASE="$NEW_BASE" IMAGE="$NEW_IMAGE" FORK="$NEW_FORK" CONFIG="$NEG_YML" \
    bash "$NL" ) > "$D/second-negative-$STAMP.launch.out" 2>&1 || say "launch rc=$?"
  t0=$(date +%s)
  wait_healthy "$NEG_TIMEOUT" "$DEAD_AFTER"; w=$?
  dt=$(( $(date +%s) - t0 ))
  docker logs qwen-intel > "$D/second-negative-$STAMP.dockerlog" 2>&1
  n=$(deaths)
  case "$w" in
    2) say "the dead-engine rule held: the wait ended after $dt s ($n deaths in the log)"
       mark "NEGATIVE boot: the dead-engine rule held, the wait ended after $dt s" ;;
    0) say "UNEXPECTED: the candidate serves with the config it was to refuse"
       mark "NEGATIVE boot: SERVES (unexpected)" ;;
    *) say "the dead-engine rule did not end the wait in $NEG_TIMEOUT s (rc=$w; $n deaths in the log)"
       mark "NEGATIVE boot: the rule did not end the wait in $NEG_TIMEOUT s" ;;
  esac
  # the container of the negative boot is the candidate's by construction
  if [ "$(image)" = "$NEW_IMAGE" ]; then docker rm -f qwen-intel > /dev/null 2>&1; fi
  sleep 3
else
  say "phase 1: stop the serving stack"
  mark "PHASE stop"
  docker logs qwen-intel > "$D/second-before-$STAMP.dockerlog" 2>&1
  docker stop -t 30 qwen-intel; STOPPED=1
  say "serving stack stopped"
  sleep 5
fi

# --------------------------------------------------------------- the second boot
say "phase 2: the second boot, $(basename "$YML2")"; mark "PHASE second-boot"
t0=$(date +%s)
( cd "$RUN" && BASE="$NEW_BASE" IMAGE="$NEW_IMAGE" FORK="$NEW_FORK" CONFIG="$YML2" \
  bash "$NL" ) > "$D/second-$STAMP.launch.out" 2>&1
rc=$?
[ "$rc" = 0 ] || say "launch rc=$rc: $(tail -n 4 "$D/second-$STAMP.launch.out" | cut -c1-200)"
w=1
if [ "$rc" = 0 ]; then wait_healthy "$BOOT_TIMEOUT" "$DEAD_AFTER"; w=$?; fi
docker logs qwen-intel > "$D/second-$STAMP.dockerlog" 2>&1
say "  boot log: Traceback $(grep -c 'Traceback' "$D/second-$STAMP.dockerlog"), ERROR $(grep -c 'ERROR' "$D/second-$STAMP.dockerlog"); $(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$D/second-$STAMP.dockerlog")"
if [ "$w" = 0 ]; then
  say "the candidate serves after $(( $(date +%s) - t0 )) s"; mark "KEPT candidate serving (second boot, $(basename "$YML2")); rollback = ./$PROD_LAUNCH"
else
  [ "$w" = 2 ] && say "the engine died in its start-up: no more waiting"
  say "the candidate did not come up"; mark "SECOND boot FAILED"
  restore; over; exit 1
fi

# -------------------------------------------------------------------- the probes
if [ -n "$PROBES" ]; then
  say "phase 3: $(echo "$PROBES" | /usr/bin/grep -c .) probes (a budget of $PROBE_BUDGET s)"; mark "PHASE probes"
  t0=$(date +%s); i=0
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    i=$((i + 1))
    if [ $(( $(date +%s) - t0 )) -ge "$PROBE_BUDGET" ]; then
      say "probe $i skipped: the budget is over"; continue
    fi
    say "probe $i: $line"
    t1=$(date +%s)
    eval "$line" > "$D/second-probe-$i-$STAMP.out" 2>&1 < /dev/null
    say "probe $i rc=$? in $(( $(date +%s) - t1 )) s -> $D/second-probe-$i-$STAMP.out"
    grep -viE 'api[_-]?key|secret|password|bearer' "$D/second-probe-$i-$STAMP.out" | /usr/bin/grep -E 'cached=|^## |tok/s|rc=' | cut -c1-200 | head -n 14 | while read -r l; do say "  $l"; done
  done <<< "$PROBES"
fi

# -------------------------------------------------------------------- the restore
restore
# The references of the probes' readings: the four probes of a window on the
# production that is back (scripts/prod-refs.sh, next to this script).
REFS_CMD=${PROD_REFS-bash "$HERE/prod-refs.sh" "$D"}
if [ -n "$REFS_CMD" ] && [ "$(health)" = 200 ]; then
  say "phase 4: the references on production"; mark "PHASE references"
  ( cd "$RUN" && eval "$REFS_CMD" ) >> "$LOG" 2>&1 || say "the references: rc=$? - the probes' readings stand without them"
fi
over
