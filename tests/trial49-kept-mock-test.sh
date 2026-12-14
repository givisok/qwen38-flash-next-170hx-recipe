#!/bin/bash
# trial49-kept-mock-test.sh - the watcher that takes the storm draws on a
# candidate the trial kept (trial49-kept.sh, offer 49) on fixtures: the
# status file of the trial (new, or still holding the last trial's last
# line), the guard's file, a driver that is alive, gone or late, the serving
# image, the health, and a stand-in for the draws. Every case is a fresh
# directory; nothing here touches a server, docker or the rig.
#   usage: tests/trial49-kept-mock-test.sh [the script]   (default: beside
#          the record's data: TRIAL49_KEPT or ./)
set -u
S=${1:-${TRIAL49_KEPT:-$(dirname "$0")/../runs/offer49-20261211/trial49-kept.sh}}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t49k-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
mk() {  # $1 = name: the case's directory with the guard's file, dated 5 s back so that anything written now is newer
  local c=$T/$1; mkdir -p "$c/j" "$c/out"; touch -d '5 seconds ago' "$c/guard.on"; echo "$c"
}
go() {  # $1 = the case's directory, $2 = the driver's command, $3.. = more assignments (KEY=VALUE); prints the watcher's rc
  local c=$1 drv=$2; shift 2; local rc
  env RUN=$c D=$c J=$c/j OUT=$c/out REF=$c/guard.on POLL=1 GONE_WAIT=1 START_GRACE=0 DRIVER_WAIT=1 GUARD_CMD=true HEALTHY_CMD=true \
    IMG_CMD='echo vllm-jump-test:a7969e71' DRIVER_CMD="$drv" "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}
draws() { echo 'echo called >> "'$1'/drawn"; true'; }

echo "== 1 kept, the driver gone, the candidate serves"
c=$(mk kept); echo "$(date -u +%FT%TZ) KEPT candidate serving (a7969e71); rollback = ./run-qwen38fn-jump.sh" > $c/j/trial.status
rc=$(go $c 'false' DRAW="$(draws $c)")
check "rc 0" test "$rc" = 0
check "the watcher ran the draws once" grepq 'the draws rc=0 :: ?$' $c/trial49-kept.log
check "the stand-in was called once" test "$(cat $c/drawn 2>/dev/null | wc -l)" = 1
check "the log has the watcher's four lines, the last after the draws" test "$(grep -c 'Z ' $c/trial49-kept.log)" = 4

echo "== 2 the trial restored production: no draws"
c=$(mk restored); echo "$(date -u +%FT%TZ) RESTORED 200 after 3 min; trial over in 80 min" > $c/j/trial.status
rc=$(go $c 'false' DRAW="$(draws $c)")
check "said so" grepq 'ended without keeping the candidate' $c/trial49-kept.log
check "no draws" test ! -e $c/drawn
check "rc 0" test "$rc" = 0

echo "== 3 the driver is gone and nothing was kept"
c=$(mk gone); echo "$(date -u +%FT%TZ) PHASE gpu tests" > $c/j/trial.status
go $c 'false' DRAW="$(draws $c)" > /dev/null
check "said so" grepq "the trial's driver is gone and the candidate is not kept" $c/trial49-kept.log
check "no draws" test ! -e $c/drawn

echo "== 4 kept, but it is not the candidate that serves"
c=$(mk other); echo "$(date -u +%FT%TZ) KEPT candidate serving" > $c/j/trial.status
go $c 'false' IMG_CMD='echo vllm-jump-test:f8d35134' DRAW="$(draws $c)" > /dev/null
check "said so" grepq 'not the candidate that serves' $c/trial49-kept.log
check "no draws" test ! -e $c/drawn

echo "== 5 kept, but nothing serves"
c=$(mk sick); echo "$(date -u +%FT%TZ) KEPT candidate serving" > $c/j/trial.status
go $c 'false' HEALTHY_CMD=false DRAW="$(draws $c)" > /dev/null
check "said so" grepq 'nothing serves: no draws' $c/trial49-kept.log
check "no draws" test ! -e $c/drawn

echo "== 6 kept while the driver still writes its last lines: the draws wait for it"
c=$(mk late); echo "$(date -u +%FT%TZ) KEPT candidate serving" > $c/j/trial.status; touch $c/alive
drv='if [ -e "'$c'/alive" ]; then rm -f "'$c'/alive"; true; else false; fi'
rc=$(go $c "$drv" DRAW="$(draws $c)")
check "the driver was seen alive and then gone" test ! -e $c/alive
check "the draws ran" grepq 'the draws rc=0' $c/trial49-kept.log
check "rc 0" test "$rc" = 0

echo "== 7 the draws fail: said with their code"
c=$(mk fails); echo "$(date -u +%FT%TZ) KEPT candidate serving" > $c/j/trial.status
rc=$(go $c 'false' DRAW='echo called >> "'$c'/drawn"; false')
check "the line carries rc=1" grepq 'the draws rc=1 ::' $c/trial49-kept.log
check "rc 1" test "$rc" = 1

echo "== 8 an empty status file is not a kept trial"
c=$(mk empty); : > $c/j/trial.status
go $c 'false' DRAW="$(draws $c)" > /dev/null
check "said so" grepq "the trial's driver is gone and the candidate is not kept: no status line" $c/trial49-kept.log
check "no draws" test ! -e $c/drawn

echo "== 9 KEPT comes late: the watcher waits while the driver lives, then draws"
c=$(mk latek); echo "$(date -u +%FT%TZ) PHASE the arm on the candidate" > $c/j/trial.status
drv='if [ -e "'$c'/alive" ]; then rm -f "'$c'/alive"; echo "$(date -u +%FT%TZ) KEPT candidate serving (late)" > "'$c'/j/trial.status"; true; else false; fi'
touch $c/alive
rc=$(go $c "$drv" DRAW="$(draws $c)")
check "the KEPT line was read" grepq 'the trial: KEPT candidate serving \(late\)' $c/trial49-kept.log
check "the draws ran after it" grepq 'the draws rc=0' $c/trial49-kept.log
check "rc 0" test "$rc" = 0

echo "== 10 the script parses"
check "bash -n" bash -n "$S"

echo "== 11 a driver command that ends in an exit cannot end the watcher"
c=$(mk exitstub); echo "$(date -u +%FT%TZ) KEPT candidate serving" > $c/j/trial.status
rc=$(go $c 'exit 1' DRAW="$(draws $c)")
check "rc 0" test "$rc" = 0
check "the draws ran" grepq 'the draws rc=0 ::' $c/trial49-kept.log

echo "== 12 the status file still holds the LAST trial's last line: it is not this trial's end"
c=$(mk stale); echo "2026-12-09T19:10:36Z trial over in 187 min" > $c/j/trial.status; touch -d '1 day ago' $c/j/trial.status
( sleep 2; echo "$(date -u +%FT%TZ) KEPT candidate serving (fresh)" > $c/j/trial.status ) &
rc=$(go $c 'true' DRAW="$(draws $c)"'; echo "storm: prompt_tokens=139242 ttft=16.55 s" > "$OUT/draw-6.out"'); wait
check "the stale line was not taken for this trial's end" notgrepq 'ended without keeping' $c/trial49-kept.log
check "the fresh KEPT line was read" grepq 'the trial: KEPT candidate serving \(fresh\)' $c/trial49-kept.log
check "the draws ran after it" grepq 'the draws rc=0 :: prompt_tokens=139242 ttft=16.55 s;' $c/trial49-kept.log
check "rc 0" test "$rc" = 0

echo "== 13 the watcher starts before the trial's driver: it waits for it inside the grace"
c=$(mk latedriver)
( sleep 3; echo "$(date -u +%FT%TZ) KEPT candidate serving (late driver)" > $c/j/trial.status; touch $c/alive ) &
rc=$(go $c '[ -e "'$c'/alive" ]' START_GRACE=60 DRAW="$(draws $c)"); wait
check "it waited, read the KEPT line and drew" grepq 'the draws rc=0' $c/trial49-kept.log
check "the KEPT line was read" grepq 'the trial: KEPT candidate serving \(late driver\)' $c/trial49-kept.log
check "rc 0" test "$rc" = 0

echo "== 14 no driver inside the grace: said so, no draws"
c=$(mk no-driver)
go $c 'false' DRAW="$(draws $c)" > /dev/null
check "said so" grepq "the trial's driver is gone and the candidate is not kept" $c/trial49-kept.log
check "no draws" test ! -e $c/drawn

echo "== 15 the guard is not running: said so, no draws"
c=$(mk noguard); echo "$(date -u +%FT%TZ) KEPT candidate serving" > $c/j/trial.status
go $c 'false' GUARD_CMD=false DRAW="$(draws $c)" > /dev/null
check "said so" grepq "the trial's guard is not running: start guard[0-9]+\.sh, then trial[0-9]+\.sh, then this watcher" $c/trial49-kept.log   # the names of the trial's own starters (49 on 12-11, 44 on 12-14)
check "no draws" test ! -e $c/drawn

echo "== 16 no guard file: the watcher's own start is the reference - a line older than it is not this trial's"
c=$(mk nofile); rm -f $c/guard.on; echo "2026-12-09T19:10:36Z trial over in 187 min" > $c/j/trial.status; touch -d '1 day ago' $c/j/trial.status
( sleep 2; echo "$(date -u +%FT%TZ) KEPT candidate serving (no file)" > $c/j/trial.status ) &
rc=$(go $c 'true' DRAW="$(draws $c)"); wait
check "said so" grepq "no guard file .*: the watcher's own start is the reference" $c/trial49-kept.log
check "the stale line was not taken for this trial's end" notgrepq 'ended without keeping' $c/trial49-kept.log
check "the fresh KEPT line was read, the draws ran" grepq 'the trial: KEPT candidate serving \(no file\)' $c/trial49-kept.log
check "rc 0" test "$rc" = 0

echo "== 17 the watcher starts late, after the trial has kept the candidate: the draws go at once"
c=$(mk watchdog-late); echo "$(date -u +%FT%TZ) KEPT candidate serving (already)" > $c/j/trial.status
rc=$(go $c 'false' DRAW="$(draws $c)")
check "the KEPT line was read" grepq 'the trial: KEPT candidate serving \(already\)' $c/trial49-kept.log
check "the draws ran" grepq 'the draws rc=0' $c/trial49-kept.log
check "rc 0" test "$rc" = 0

rm -rf "$T"
echo "trial49-kept-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
