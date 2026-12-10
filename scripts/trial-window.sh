#!/bin/bash
# The window of a server-down trial: when the trial has kept the candidate serving,
# the probes on it (each guarded: a failed one is reported, the window goes on),
# then - after a hold of WINDOW_HOLD seconds (default 240), which a
# window-release file ends at once - production comes back through the
# hardened switch-to.sh. The guard is the net behind it (900 s after KEPT).
# The marks are read after the stamp (see guard.sh; 2026-12-10 the live
# window never saw the trial's end for the same reason).
# The probes are this recipe's (runs/jump-next/scripts/probes); RESTORE_CMD is
# the switch as in the guard. After the restore the same four probes run once
# more, on the production that is back (scripts/prod-refs.sh, next to this
# script): the references of the window's readings - give the window
# PROD_IMAGE and prod-refs.sh refuses a container that is not production's.
# Knobs: J (ST = J/trial.status), NEWER, WINDOW_HOLD, POLL, PROBE, PROD_REFS
# (0 = no references), PROD_REFS_CMD (the command; the mock test's); for the
# mock test (tests/trial-window-mock-test.sh) also P, RUN.
RUN=${RUN:-/root/qwen38fn}
D=${D:?set D to the trial directory}
J=${J:-$RUN/runs/jump-next}
P=${P:-$J/scripts/probes}
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}
ST=${ST:-$J/trial.status}
NEWER=${NEWER:-$D/trial-launch.out}
HOLD=${WINDOW_HOLD:-240}
POLL=${POLL:-15}
mark() {  # the status file's last line without its UTC stamp: "<stamp> KEPT ..." -> "KEPT ..."
  local l; l=$(tail -n 1 "$ST" 2>/dev/null)
  [[ "$l" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]+Z\  ]] && l="${l#* }"
  printf '%s\n' "$l"
}
PROBE=${PROBE:-1}
HERE=$(dirname "$(readlink -f "$0")")
PROD_REFS=${PROD_REFS:-1}
umask 077
say() { echo "$(date -u +%FT%TZ) $*" >> "$D/window.log"; }
t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 10800 ]; do
  if [ "$ST" -nt "$NEWER" ] 2>/dev/null; then
    last=$(mark)
    case "$last" in
      KEPT*) break ;;
      RESTORED*|DOWN*|WARM*|"trial over"*) say "the trial ended without a kept candidate ($(echo "$last" | cut -c1-90)): no window"; exit 0 ;;
    esac
  fi
  sleep "$POLL"
done
case "$(mark)" in KEPT*) ;; *) say "no kept candidate in 3 h: no window"; exit 0 ;; esac
kept=$(date +%s)
say "the candidate is kept: $(echo "$last" | cut -c1-100)"
left() { echo $(( 900 - ( $(date +%s) - kept ) )); }
probe() {  # $1 = seconds, $2 = name, rest = the command
  local sec=$1 name=$2; shift 2; local t rc
  if [ "$(left)" -lt 60 ]; then say "probe $name: skipped, $(left) s of the guard's window left"; return; fi
  t=$(date +%s)
  ( "$@" ) > "$D/window-$name.raw" 2>&1 < /dev/null
  rc=$?
  /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' "$D/window-$name.raw" | cut -c1-220 > "$D/window-$name.out"
  rm -f "$D/window-$name.raw"
  say "probe $name rc=$rc in $(( $(date +%s) - t )) s -> window-$name.out ($(/usr/bin/grep -cE '^[1-9][0-9]* (x |of )|^ +[0-9]+ x |cached=' "$D/window-$name.out") result lines)"
}
if [ "$PROBE" = 1 ]; then
  probe 400 retention bash "$P/retention-branch.sh" trial-a796-69899
  probe 700 hermes bash "$P/hermes-probe.sh" 120 120
  probe 500 interleave bash "$P/interleave-probe.sh" cand 11
  if [ "$(left)" -gt 300 ]; then probe 500 hermes-raw bash "$P/hermes-raw.sh" cand 200; fi
fi
say "the probes are over: a hold of $HOLD s (touch $D/window-release to end it)"
t=$(date +%s)
while [ $(( $(date +%s) - t )) -lt "$HOLD" ] && [ ! -e "$D/window-release" ] && [ "$(left)" -gt 45 ]; do sleep 5; done
say "restoring production through switch-to.sh ($(/usr/bin/grep -c . /dev/null; echo))"
[ -n "${RESTORE_CMD:-}" ] || { say "cannot restore: RESTORE_CMD is not set"; exit 2; }
touch "$D/window.restore"
( cd "$RUN" && eval "$RESTORE_CMD" > "$D/window-switch.out" 2>&1 )
say "the switch ended rc=$?: $(tail -n 1 "$(ls -t "$J"/switch-*.status 2>/dev/null | head -n 1)" 2>/dev/null | cut -c1-120)"
# The references of this window's readings: the same four probes on the
# production that is back. prod-refs.sh refuses by itself when production is
# not serving or is not on PROD_IMAGE; a failure here costs the references,
# not production.
if [ "$PROD_REFS" = 1 ]; then
  say "the references on production (scripts/prod-refs.sh)"
  ( cd "$RUN" && eval "${PROD_REFS_CMD:-bash \"$HERE/prod-refs.sh\" \"$D\" \"$YML\"}" ) >> "$D/window.log" 2>&1 \
    || say "the references: rc=$? - the candidate's readings stand without them"
fi
