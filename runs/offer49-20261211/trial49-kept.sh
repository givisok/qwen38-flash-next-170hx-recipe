#!/bin/bash
# trial49-kept.sh - offer 49: when the trial KEEPS the candidate serving
# (KEEP_NEW=1), take the storm draws of offers 46/49 on that very boot (a
# cold 139k-token prompt beside 4, 6 and 8 decoders: py-spy on the workers,
# the server's counters) inside the guard's grace, then leave - the guard
# restores production. It stops nothing and restores nothing.
# Started detached BEFORE trial49.sh (scripts/ct.sh launch). Knobs for a mock
# test (tests/trial49-kept-mock-test.sh): RUN, D, J, W, DRAW, OUT, POLL,
# GONE_WAIT, IMG_CMD, DRIVER_CMD, HEALTHY_CMD.
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-a796-69899}
J=${J:-$RUN/runs/jump-next}
W=${W:-$D/w46}
OUT=${OUT:-$D/trial49/draws}
DRAW=${DRAW:-timeout 600 bash "$W/w46-draws.sh" "$OUT" 4 6:540000 8:540000}
POLL=${POLL:-15}
GONE_WAIT=${GONE_WAIT:-30}   # a gone driver is given this long to write its last line
IMG_CMD=${IMG_CMD:-docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null}
DRIVER_CMD=${DRIVER_CMD:-pgrep -f "$D/bin/[b]ase-trial.sh"}
LOG=$D/trial49-kept.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
# the three knob commands run in subshells: whatever they leave behind (an exit
# included) ends there, not the watcher
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
last() { tail -n 1 "$J/trial.status" 2>/dev/null; }
driver_alive() { ( eval "$DRIVER_CMD" ) > /dev/null 2>&1; }
say "waiting for the trial's KEPT in $J/trial.status"
while :; do
  l=$(last)
  case "$l" in
    KEPT*) break ;;
    RESTORED*|DOWN*|"trial over"*) say "the trial ended without keeping the candidate: $l"; exit 0 ;;
  esac
  if ! driver_alive; then
    sleep "$GONE_WAIT"
    l=$(last)
    case "$l" in
      KEPT*) break ;;
      *) say "the trial's driver is gone and the candidate is not kept: ${l:-no status line}"; exit 0 ;;
    esac
  fi
  sleep "$POLL"
done
say "the trial: $(echo "$l" | cut -c1-120)"
t0=$(date +%s)
while driver_alive; do
  [ $(( $(date +%s) - t0 )) -lt 120 ] || { say "the trial's driver still runs after 120 s: the draws go beside it"; break; }
  sleep 5
done
img=$( ( eval "$IMG_CMD" ) 2>/dev/null | head -n 1)
[ "$img" = vllm-jump-test:a7969e71 ] || { say "not the candidate that serves (${img:-no container}): no draws"; exit 0; }
healthy || { say "nothing serves: no draws"; exit 0; }
say "the candidate is kept: the storm draws at K = 4, 6, 8"
( eval "$DRAW" ) >> "$LOG" 2>&1   # a subshell: the draws' exit is read here, whatever they leave behind
rc=$?
say "the draws rc=$rc :: $(grep -h 'storm: prompt' "$OUT"/draw-*.out 2>/dev/null | /usr/bin/grep -oE 'prompt_tokens=[0-9]+ ttft=[0-9.]+ s' | tr '\n' ';')"
exit "$rc"
