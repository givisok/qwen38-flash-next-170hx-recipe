#!/bin/bash
# postwait44.sh - the server-down trial of 2026-12-14: when the trial is
# over and production is back (the guard's switch after the kept window, or
# the driver's own restore when the candidate was not kept), run the post
# pass on it (post44.sh: the references, the logprobs of the boot, the lanes,
# a storm, bi_probe). Started detached before the trial (scripts/ct.sh
# launch), after probes44.sh; it acts only on lines newer than its own start.
# It waits until production serves with its image and no switch runs; when
# nothing brought production back inside WAIT seconds, it says so and leaves.
# Knobs for a mock test (tests/trial44-postwait-mock-test.sh): RUN, D, J,
# POST, WAIT, POLL, SETTLE_WAIT, HEALTHY_CMD, IMG_CMD, SWITCH_CMD.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
J=${J:-$RUN/runs/jump-next}
POST=${POST:-$D/post44.sh}
WAIT=${WAIT:-14400}         # the trial's phases and the kept window: under 2 h 30 min
POLL=${POLL:-30}
SETTLE_WAIT=${SETTLE_WAIT:-1800}   # after the restore's word: this long for production to serve with no switch running
LOG=$D/postwait44.log
F='api[_-]?key|secret|password|bearer'
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
image() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
switch_runs() {
  if [ -n "${SWITCH_CMD:-}" ]; then ( eval "$SWITCH_CMD" ) > /dev/null 2>&1
  else pgrep -f "runs/jump-next/scripts/[s]witch-to.sh" > /dev/null; fi
}
prod_serves() { [ "$(image)" = vllm-jump-test:f8d35134 ] && healthy; }
: > "$D/postwait44.start"
say "waiting for production to come back after the trial (the guard's switch, or the driver's own restore), at most $WAIT s"
t0=$(date +%s); word=""
while :; do
  if [ "$D/guard.log" -nt "$D/postwait44.start" ] 2>/dev/null && /usr/bin/grep -q 'the switch ended rc=' "$D/guard.log" 2>/dev/null; then
    word="the guard's switch ended"
  elif [ "$J/trial.status" -nt "$D/postwait44.start" ] 2>/dev/null \
       && tail -n 1 "$J/trial.status" 2>/dev/null | /usr/bin/grep -qE '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z (RESTORED|DOWN|trial over)'; then
    word="the driver's own restore: $(tail -n 1 "$J/trial.status" | cut -c1-80)"
  fi
  [ -n "$word" ] && break
  [ $(( $(date +%s) - t0 )) -lt "$WAIT" ] || { say "no restore inside $WAIT s: nothing done (production serves: $(prod_serves && echo yes || echo no))"; exit 0; }
  sleep "$POLL"
done
say "$word: waiting for production to serve with no switch running"
t1=$(date +%s)
until prod_serves && ! switch_runs; do
  [ $(( $(date +%s) - t1 )) -lt "$SETTLE_WAIT" ] || { say "production does not serve $SETTLE_WAIT s after the restore's word: the post pass is not run (image $(image), health $(healthy && echo 200 || echo down))"; exit 1; }
  sleep "$POLL"
done
say "production serves: the post pass ($POST)"
bash "$POST" >> "$LOG" 2>&1
rc=$?
say "POSTWAIT DONE: post44.sh rc=$rc; health $(healthy && echo 200 || echo down)"
exit "$rc"
