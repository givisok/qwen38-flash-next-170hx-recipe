#!/bin/bash
# The guard of a server-down trial: production comes back whatever happens to the
# agent's session. It stops nothing. Once the trial has kept the candidate
# serving (KEEP_NEW=1), it gives GUARD_GRACE seconds (default 900) for the
# probes; if production is not back by then, it restores it through the
# hardened switch-to.sh. A trial that ended or died without production back
# gets the same (GUARD_END_WAIT seconds, default 120; a driver that is gone
# while nothing serves, three polls running).
# The marks are read after the stamp: the status file's lines are
# "<UTC stamp> KEPT ...". (2026-12-10: the first version matched the bare
# mark, saw none on the live rig, and would never have restored production
# after a kept candidate; its mock fed it bare lines.)
# Given, not defaulted: D, PROD_IMAGE, RESTORE_CMD (a shell command run from
# RUN that brings production back: the hardened switch-to.sh with
# production's launcher and its fallback). Knobs: J, ST, ON, GL, MARK,
# GUARD_GRACE, GUARD_END_WAIT, GUARD_POLL; for the mock test
# (tests/trial-guard-mock-test.sh) also RUN, HEALTHY_CMD, IMG_CMD,
# DRIVER_CMD.
RUN=${RUN:-/root/qwen38fn}
D=${D:?set D to the trial directory}
J=${J:-$RUN/runs/jump-next}
ST=${ST:-$J/trial.status}
ON=${ON:-$D/guard.on}
GL=${GL:-$D/guard.log}
MARK=${MARK:-$D/guard.restored}
GRACE=${GUARD_GRACE:-900}
END_WAIT=${GUARD_END_WAIT:-120}
POLL=${GUARD_POLL:-20}
PROD_IMAGE=${PROD_IMAGE:?set PROD_IMAGE to the image tag of the production stack}
say() { echo "$(date -u +%FT%TZ) $*" >> "$GL"; }
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then eval "$HEALTHY_CMD"
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
img() {
  if [ -n "${IMG_CMD:-}" ]; then eval "$IMG_CMD"
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
driver_alive() {
  if [ -n "${DRIVER_CMD:-}" ]; then eval "$DRIVER_CMD"
  else pgrep -f "$D/bin/base-trial.sh" > /dev/null || pgrep -f "jump-deepcheck|deep-logprob|ab_run.sh|base-arm.sh" > /dev/null; fi
}
prod_back() { [ "$(img)" = "$PROD_IMAGE" ] && healthy; }
mark() {  # the status file's last line without its UTC stamp: "<stamp> KEPT ..." -> "KEPT ..."
  local l; l=$(tail -n 1 "$ST" 2>/dev/null)
  [[ "$l" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]+Z\  ]] && l="${l#* }"
  printf '%s\n' "$l"
}
restore() {
  [ -n "${RESTORE_CMD:-}" ] || { say "cannot restore ($1): RESTORE_CMD is not set"; exit 2; }
  say "$1: restoring through switch-to.sh"
  touch "$MARK"
  ( cd "$RUN" || say "cannot cd to $RUN"; eval "$RESTORE_CMD" > /dev/null 2>&1 )
  say "the switch ended rc=$?"
}
touch "$ON"
say "guard on: grace $GRACE s, end wait $END_WAIT s, poll $POLL s; the image now $(img), healthy $(healthy && echo yes || echo no)"
kind=""; kept_at=0; dead=0
while [ -e "$ON" ]; do
  if [ -z "$kind" ]; then
    if [ "$ST" -nt "$ON" ] 2>/dev/null; then
      last=$(mark)
      case "$last" in
        KEPT*) kind=kept ;;
        RESTORED*|DOWN*|WARM*|"trial over"*) kind=ended ;;
      esac
      if [ -n "$kind" ]; then kept_at=$(date +%s); say "the trial: $(echo "$last" | cut -c1-90)"; fi
    fi
    if [ -z "$kind" ]; then
      if healthy || driver_alive; then dead=0; else dead=$((dead + 1)); fi
      if [ "$dead" -ge 3 ]; then restore "nothing serves and the trial's driver is gone"; exit 0; fi
      sleep "$POLL"
      continue
    fi
  fi
  if prod_back; then say "production is back; the guard leaves"; exit 0; fi
  if [ "$kind" = kept ]; then
    [ $(( $(date +%s) - kept_at )) -lt "$GRACE" ] || { restore "the window of $GRACE s is over"; exit 0; }
  else
    [ $(( $(date +%s) - kept_at )) -lt "$END_WAIT" ] || { restore "the trial ended without production back"; exit 0; }
  fi
  sleep "$POLL"
done
say "guard off by hand"
