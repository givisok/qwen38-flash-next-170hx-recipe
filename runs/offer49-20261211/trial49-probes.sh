#!/bin/bash
# trial49-probes.sh - offer 50: the four probes of a window (the retention
# branch, Hermes through the parser, interleave, Hermes raw) on the candidate
# the trial keeps - right after trial49-kept.sh has taken its draws, inside
# the guard's grace. They are the readings the switch's "no regression"
# needs: on 12-10 the Hermes probe was what showed the candidate's loss, and
# the rule had no line for it. prod-refs.sh does the work (PROD_IMAGE = the
# candidate, a budget of seconds, the candidate's config for the retention
# probe). It stops nothing and restores nothing.
# Order by the word: guard.sh, trial49.sh, trial49-kept.sh, then this one
# (all detached). It waits for the watcher's last line; when the draws did
# not run (the trial ended, another image serves) there are no probes. The
# probes run only while at least MIN_LEFT seconds of the guard's grace remain
# (the grace is counted from the guard's own KEPT line).
# Knobs for the mock test (tests/trial49-probes-mock-test.sh): RUN, D, W,
# KEPTLOG, GUARDLOG, OUT, YML, IMG, GRACE, MIN_LEFT, WAIT, POLL, REFS,
# HEALTHY_CMD, IMG_CMD, KEPT_AT_CMD, WATCHER_CMD.
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-a796-69899}
W=${W:-$D/w46}
KEPTLOG=${KEPTLOG:-$D/trial49-kept.log}
GUARDLOG=${GUARDLOG:-$D/guard.log}
OUT=${OUT:-$D/trial49/probes}
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
IMG=${IMG:-vllm-jump-test:a7969e71}
GRACE=${GRACE:-900}          # the guard's grace, as guard.sh was started
MIN_LEFT=${MIN_LEFT:-240}    # the probes start only with this much of it left
WAIT=${WAIT:-10800}          # this long for the watcher's last line (the first run, with 2400, ran out three minutes before KEPT: the phases before the arm take 25 min, the arm 33)
POLL=${POLL:-10}
LOG=$D/trial49-probes.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
# the knob commands run in subshells: whatever they leave behind ends there
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
img() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
kept_at() {  # the epoch of the guard's KEPT line
  if [ -n "${KEPT_AT_CMD:-}" ]; then ( eval "$KEPT_AT_CMD" ); return; fi
  local s
  s=$(grep ' the trial: KEPT' "$GUARDLOG" 2>/dev/null | tail -n 1 | cut -c1-20)
  [ -n "$s" ] && date -u -d "$s" +%s
}
watcher_alive() {
  if [ -n "${WATCHER_CMD:-}" ]; then ( eval "$WATCHER_CMD" )
  else pgrep -f "$D/[t]rial49-kept.sh" > /dev/null; fi
}
last_line() {  # the watcher's last line that ends its wait
  grep -E ' the draws rc=|: no draws$|ended without keeping|driver is gone|guard is not running' "$KEPTLOG" 2>/dev/null | tail -n 1
}
say "waiting for the watcher's last line in $KEPTLOG"
t0=$(date +%s); l=""
while [ $(( $(date +%s) - t0 )) -lt "$WAIT" ]; do
  l=$(last_line)
  [ -n "$l" ] && break
  watcher_alive || { say "the watcher is gone and took no draws: no probes"; exit 0; }
  sleep "$POLL"
done
[ -n "$l" ] || { say "no last line of the watcher after $WAIT s: no probes"; exit 0; }
case "$l" in
  *" the draws rc="*) ;;
  *) say "the watcher took no draws ($(echo "$l" | cut -d' ' -f2- | cut -c1-90)): no probes"; exit 0 ;;
esac
[ "$(img)" = "$IMG" ] || { say "not the candidate that serves ($(img)): no probes"; exit 0; }
healthy || { say "nothing serves: no probes"; exit 0; }
k=$(kept_at)
[ -n "$k" ] || { say "no KEPT line in $GUARDLOG: no probes"; exit 0; }
left=$(( k + GRACE - $(date +%s) ))
[ "$left" -ge "$MIN_LEFT" ] || { say "only $left s of the guard's grace left: no probes"; exit 0; }
mkdir -p "$OUT"
b=$(( left - 60 )); [ "$b" -ge 60 ] || b=60
say "the four probes on the candidate: $left s of the grace left, budget $b s -> $OUT"
( PROD_IMAGE="$IMG" BUDGET="$b" timeout "$left" bash "${REFS:-$W/prod-refs.sh}" "$OUT" "$YML" ) >> "$LOG" 2>&1   # a subshell: the probes' exit is read here
rc=$?
say "the probes rc=$rc :: $(grep -hE 'probe .* rc=' "$OUT/prod-refs.log" 2>/dev/null | tail -n 4 | sed 's/^[^ ]* //' | tr '\n' ';')"
exit "$rc"
