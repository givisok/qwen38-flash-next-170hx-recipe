#!/bin/bash
# trial49-deadline-mock-test.sh - the backstop of the morning trial
# (trial49-deadline.sh, offer 49) on fixtures: the deadline already passed,
# and production serving, the candidate serving, nothing serving, a restore
# that works and one that fails, a switch that still runs. Every case is a
# fresh directory; nothing here touches a server, docker or the rig.
#   usage: tests/trial49-deadline-mock-test.sh [the script]   (default:
#          beside the record's data: TRIAL49_DEADLINE or ./)
set -u
S=${1:-${TRIAL49_DEADLINE:-$(dirname "$0")/../runs/offer49-20261211/trial49-deadline.sh}}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t49d-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
grepf() { grep -qF -- "$1" "$2" 2>/dev/null; }   # a fixed string (the date's +%s is not a pattern)
mk() {  # $1 = name, $2 = the serving image or none, $3 = health (200 or down): the case's directory with the two states as files
  local c=$T/$1; mkdir -p "$c/run"; echo "${2:-none}" > "$c/img"; echo "${3:-down}" > "$c/health"; echo "$c"
}
go() {  # $1 = the case's directory, $2.. = assignments (KEY=VALUE); prints the script's rc
  local c=$1; shift; local rc
  env RUN=$c/run D=$c DEADLINE=$(( $(date +%s) - 5 )) POLL=1 \
    IMG_CMD="cat $c/img" HEALTHY_CMD="[ \"\$(cat $c/health)\" = 200 ]" "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}
prodback() { echo "echo vllm-jump-test:f8d35134 > $1/img; echo 200 > $1/health"; }
restore() { echo "echo restored >> $1/restored"; echo "${2:-true}"; }
n() { cat "$1" 2>/dev/null | wc -l | tr -d ' '; }

echo "== 1 the deadline is over and production serves: nothing is done"
c=$(mk serving vllm-jump-test:f8d35134 200)
rc=$(go $c KILL_CMD="echo killed >> $c/killed" RESTORE_CMD="$(restore $c)")
check "rc 0" test "$rc" = 0
check "said so" grepq "the deadline: production serves .*: nothing to do" $c/trial49-deadline.log
check "the driver was not ended" test ! -e $c/killed
check "no restore" test ! -e $c/restored

echo "== 2 the candidate serves at the deadline: the driver is ended, the guard's path brings production back: no restore here"
c=$(mk kept vllm-jump-test:a7969e71 200)
rc=$(go $c KILL_CMD="echo killed >> $c/killed; $(prodback $c)" RESTORE_CMD="$(restore $c)")
check "rc 0" test "$rc" = 0
check "the driver was ended once" test "$(n $c/killed)" = 1
check "said with the count of seconds" grepq "production is back [0-9]+ s after the driver was ended" $c/trial49-deadline.log
check "no restore" test ! -e $c/restored

echo "== 3 nothing serves and nothing comes back: the driver is ended, then the restore"
c=$(mk dead none down)
rc=$(go $c KILL_CMD="echo killed >> $c/killed" RESTORE_CMD="$(restore $c)" SWITCH_CMD=false DRIVER_WAIT=3)
check "rc 0" test "$rc" = 0
check "the driver was ended once" test "$(n $c/killed)" = 1
check "the restore ran once" test "$(n $c/restored)" = 1
check "said what it saw" grepq "the deadline: health down, the image none: ending the trial's driver" $c/trial49-deadline.log
check "the log ends with NO: the restore stand-in brings nothing back" grepq "the switch ended rc=0; production serves: NO" $c/trial49-deadline.log

echo "== 4 the restore fails: its code is the script's"
c=$(mk dead2 none down)
rc=$(go $c KILL_CMD=true RESTORE_CMD="$(restore $c false)" SWITCH_CMD=false DRIVER_WAIT=2)
check "rc 1" test "$rc" = 1
check "said rc=1" grepq "the switch ended rc=1" $c/trial49-deadline.log

echo "== 5 a switch still runs: it is waited for, and when it brings production back no second switch starts"
c=$(mk switching none down)
sw='if [ -e "'$c'/sw" ]; then echo vllm-jump-test:f8d35134 > "'$c'/img"; echo 200 > "'$c'/health"; false; else touch "'$c'/sw"; true; fi'
rc=$(go $c KILL_CMD=true RESTORE_CMD="$(restore $c)" SWITCH_CMD="$sw" DRIVER_WAIT=2 SWITCH_WAIT=20)
check "rc 0" test "$rc" = 0
check "said so" grepq "production is back after the switches ended" $c/trial49-deadline.log
check "no restore" test ! -e $c/restored

echo "== 6 production serves but is not healthy: it is not production that serves"
c=$(mk sick vllm-jump-test:f8d35134 down)
rc=$(go $c KILL_CMD="echo killed >> $c/killed; echo 200 > $c/health" RESTORE_CMD="$(restore $c)")
check "rc 0" test "$rc" = 0
check "the driver was ended" test "$(n $c/killed)" = 1
check "no restore: production came back healthy" test ! -e $c/restored

echo "== 7 the script parses, and its default deadline is in the future of the trial it guards"
check "bash -n" bash -n "$S"
check "the default deadline line carries its zone before -d" grepf "${EXPECT_LINE:-TZ=Europe/Moscow date -d '2026-12-11 08:15:00' +%s}" "$S"   # EXPECT_LINE: a copy's own deadline line

echo "== 8 a knob command that ends in an exit cannot end the backstop"
c=$(mk exitstub vllm-jump-test:a7969e71 200)
rc=$(go $c KILL_CMD="exit 3" RESTORE_CMD="$(restore $c)" SWITCH_CMD=false DRIVER_WAIT=2)
check "rc 0" test "$rc" = 0
check "the backstop went on to its restore" test "$(n $c/restored)" = 1
check "said it restored" grepq "still not production that serves: restoring through switch-to.sh" $c/trial49-deadline.log

echo "== 9 a deadline that is not a number: nothing is done, rc 2 (an empty one cannot reach the script: bash takes the default for it)"
c=$(mk garbage vllm-jump-test:a7969e71 200)
rc=$(env RUN=$c/run D=$c DEADLINE=soon POLL=1 IMG_CMD="cat $c/img" HEALTHY_CMD="[ \"\$(cat $c/health)\" = 200 ]" KILL_CMD="echo killed >> $c/killed" RESTORE_CMD="$(restore $c)" bash "$S" > "$c/run.out" 2>&1 < /dev/null; echo $?)
check "rc 2" test "$rc" = 2
check "said so" grepq "the deadline is not a number" $c/run.out
check "the driver was not ended" test ! -e $c/killed
check "no restore" test ! -e $c/restored

echo "== 10 the script's default deadline: 08:15 MSK of 2026-12-11 on this box's date (the rig's live run caught an empty one)"
want=$(date -u -d "${EXPECT_UTC:-2026-12-11 05:15:00}" +%s)   # EXPECT_UTC: a copy's own default deadline, in UTC
got=$(bash -c 'DEADLINE=${DEADLINE:-$(TZ=Europe/Moscow date -d "$(grep -oE "[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}" "$1" | head -n 1)" +%s)}; echo $DEADLINE' _ "$S")
check "the script's default deadline computes to the epoch of 05:15 UTC (08:15 MSK)" test "$got" = "$want"

rm -rf "$T"
echo "trial49-deadline-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
