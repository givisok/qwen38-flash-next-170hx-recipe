#!/bin/bash
# kept44.sh - the server-down trial of 2026-12-14: when the trial KEEPS the
# candidate serving (KEEP_NEW=1), take the storm draws (a cold 139k-token
# prompt beside 4, 6 and 8 decoders: py-spy on the workers, the server's
# counters) on that very boot, inside the guard's grace, then leave - the
# guard restores production when its grace is over.
#
# Order by the word: guard44.sh, then trial44.sh, then this one, then
# probes44.sh, then deadline44.sh (all detached, scripts/ct.sh launch).
# It reads only the trial's status marks that are NEWER THAN THE GUARD'S
# START (the guard's ON file): the status file keeps the last trial's last
# line until the new trial writes, and an earlier "trial over" must not end
# this watcher; and every mark is read after its UTC stamp. The fixed guard
# must be running when this starts; the trial's driver is given START_GRACE
# seconds to appear.
# This is trial49-kept.sh (runs/offer49-20261211/, 79f4111bb5adbf0a) with
# its directory and one knob: IMG, the candidate's image. The log keeps the
# name the mock test reads (trial49-kept.log, in this trial's directory).
# Knobs for a mock test (tests/trial49-kept-mock-test.sh): RUN, D, J, W,
# IMG, DRAW, OUT, POLL, GONE_WAIT, START_GRACE, DRIVER_WAIT, IMG_CMD,
# DRIVER_CMD, HEALTHY_CMD, GUARD_CMD, REF.
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
J=${J:-$RUN/runs/jump-next}
W=${W:-$D/w46}
IMG=${IMG:-vllm-jump-test:44d15cc4}
OUT=${OUT:-$D/trial44/draws}
DRAW=${DRAW:-timeout 600 bash "$W/w46-draws.sh" "$OUT" 4 6:540000 8:540000}
POLL=${POLL:-15}
GONE_WAIT=${GONE_WAIT:-30}        # a gone driver is given this long to write its last line
START_GRACE=${START_GRACE:-120}   # the driver may take this long to appear after the watcher
DRIVER_WAIT=${DRIVER_WAIT:-120}   # after KEPT: this long for the driver to write its last lines
IMG_CMD=${IMG_CMD:-docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null}
DRIVER_CMD=${DRIVER_CMD:-pgrep -f "$D/bin/[b]ase-trial.sh"}
GUARD_CMD=${GUARD_CMD:-pgrep -f "$D/bin2/[t]rial-guard.sh"}   # the fixed guard (guard44.sh starts it)
REF=${REF:-$D/guard.on}           # touched when the guard of THIS trial started
LOG=$D/trial49-kept.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
# the three knob commands run in subshells: whatever they leave behind (an exit
# included) ends there, not the watcher
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
driver_alive() { ( eval "$DRIVER_CMD" ) > /dev/null 2>&1; }
( eval "$GUARD_CMD" ) > /dev/null 2>&1 || { say "the trial's guard is not running: start guard44.sh, then trial44.sh, then this watcher"; exit 0; }
[ -f "$REF" ] || { say "no guard file $REF: the watcher's own start is the reference"; REF=$LOG.start; : > "$REF"; }
last() {  # the trial's last mark, if it is newer than the guard's start, else nothing.
  # The driver writes "<UTC stamp> KEPT ..." - the mark is read after the
  # stamp. (2026-12-11: this matched the bare word at the start of the line,
  # the mark was never seen, and a kept candidate was left without its
  # draws - runs/trial49-20261211.txt)
  if [ "$J/trial.status" -nt "$REF" ] 2>/dev/null; then
    tail -n 1 "$J/trial.status" 2>/dev/null | sed -E 's/^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z //'
  fi
}
say "waiting for the trial's KEPT in $J/trial.status (lines newer than $REF)"
t0=$(date +%s)
while :; do
  l=$(last)
  case "$l" in
    KEPT*) break ;;
    RESTORED*|DOWN*|"trial over"*) say "the trial ended without keeping the candidate: $l"; exit 0 ;;
  esac
  if ! driver_alive; then
    if [ $(( $(date +%s) - t0 )) -lt "$START_GRACE" ]; then sleep "$POLL"; continue; fi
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
  [ $(( $(date +%s) - t0 )) -lt "$DRIVER_WAIT" ] || { say "the trial's driver still runs after $DRIVER_WAIT s: the draws go beside it"; break; }
  sleep 5
done
img=$( ( eval "$IMG_CMD" ) 2>/dev/null | head -n 1)
[ "$img" = "$IMG" ] || { say "not the candidate that serves (${img:-no container}): no draws"; exit 0; }
healthy || { say "nothing serves: no draws"; exit 0; }
say "the candidate is kept: the storm draws at K = 4, 6, 8"
( eval "$DRAW" ) >> "$LOG" 2>&1   # a subshell: the draws' exit is read here, whatever they leave behind
rc=$?
say "the draws rc=$rc :: $(grep -h 'storm: prompt' "$OUT"/draw-*.out 2>/dev/null | /usr/bin/grep -oE 'prompt_tokens=[0-9]+ ttft=[0-9.]+ s' | tr '\n' ';')"
exit "$rc"
