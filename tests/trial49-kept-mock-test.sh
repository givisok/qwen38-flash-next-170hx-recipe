#!/bin/bash
# trial49-kept-mock-test.sh - the watcher that takes the storm draws on a
# candidate the trial kept (trial49-kept.sh, offer 49) on fixtures: the
# status file of the trial, a driver that is alive or gone, the serving
# image, the health, and a stand-in for the draws. Every case is a fresh
# directory; nothing here touches a server, docker or the rig.
#   usage: tests/trial49-kept-mock-test.sh [the script]   (default: beside
#          the trial's wrappers on the rig: taken from TRIAL49_KEPT or ./)
set -u
S=${1:-${TRIAL49_KEPT:-$(dirname "$0")/../trial49-kept.sh}}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t49k-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
run() {  # $1 = name, $2 = the trial's last status line, $3 = the driver: no | toggle | late, $4 = image, $5 = healthy?
  #   no     the driver is gone from the start
  #   toggle the driver is alive; its first call sees it alive, the next one gone
  #   late   the driver is alive; its first call finds the trial's KEPT line written and itself gone
  # The stubs expand the case's directory NOW (in single quotes a $T would be read inside the watcher, where it is not set).
  local c=$T/$1; mkdir -p "$c/j" "$c/out"
  [ -n "$2" ] && echo "$2" > "$c/j/trial.status"
  [ "$3" != no ] && touch "$c/alive"
  [ "$5" = yes ] && touch "$c/healthy"
  local drv='[ -e "'"$c"'/alive" ]'
  [ "$3" = toggle ] && drv='if [ -e "'"$c"'/alive" ]; then rm -f "'"$c"'/alive"; true; else false; fi'
  [ "$3" = late ] && drv='if [ -e "'"$c"'/alive" ]; then rm -f "'"$c"'/alive"; echo "KEPT candidate serving (late)" > "'"$c"'/j/trial.status"; true; else false; fi'
  # the stand-in returns its code with its last test (an `exit` inside eval would end the watcher itself)
  local rc
  env RUN=$c D=$c J=$c/j OUT=$c/out POLL=1 GONE_WAIT=1 DRAW_RC=${DRAW_RC:-0} IMG_CMD="echo $4" HEALTHY_CMD='[ -e "'"$c"'/healthy" ]' DRIVER_CMD="$drv" \
    DRAW='mkdir -p "$OUT"; echo called >> "'"$c"'/drawn"; echo "storm: prompt_tokens=139242 ttft=16.55 s" > "$OUT/draw-6.out"; [ "${DRAW_RC:-0}" = 0 ]' \
    bash "$S" > "$c/run.out" 2>&1 < /dev/null
  rc=$?
  echo "$rc" > "$c/rc"
}
grepq() { grep -qE "$1" "$2"; }

echo "== 1 kept, the driver gone, the candidate serves"
run kept "KEPT candidate serving (a7969e71); rollback = ./run-qwen38fn-jump.sh" no vllm-jump-test:a7969e71 yes
check "the driver was never alive" test ! -e $T/kept/alive
check "the draws ran once" grepq 'the draws rc=0 :: prompt_tokens=139242 ttft=16.55 s;' $T/kept/trial49-kept.log
check "rc 0" grepq '^0$' $T/kept/rc
check "the stand-in was called once" grepq '^called$' $T/kept/drawn
check "the log has the watcher's four lines, the last after the draws" test "$(grep -c 'Z ' $T/kept/trial49-kept.log)" = 4

echo "== 2 the trial restored production: no draws"
run restored "RESTORED 200 after 3 min; trial over in 80 min" no vllm-jump-test:f8d35134 yes
check "said so" grepq 'ended without keeping the candidate' $T/restored/trial49-kept.log
check "no draws" test ! -e $T/restored/drawn
check "rc 0" grepq '^0$' $T/restored/rc

echo "== 3 the driver is gone and nothing was kept"
run gone "PHASE gpu tests" no vllm-jump-test:a7969e71 yes
check "said so" grepq "the trial's driver is gone and the candidate is not kept" $T/gone/trial49-kept.log
check "no draws" test ! -e $T/gone/drawn

echo "== 4 kept, but it is not the candidate that serves"
run other "KEPT candidate serving" no vllm-jump-test:f8d35134 yes
check "said so" grepq 'not the candidate that serves' $T/other/trial49-kept.log
check "no draws" test ! -e $T/other/drawn

echo "== 5 kept, but nothing serves"
run sick "KEPT candidate serving" no vllm-jump-test:a7969e71 no
check "said so" grepq 'nothing serves: no draws' $T/sick/trial49-kept.log
check "no draws" test ! -e $T/sick/drawn

echo "== 6 kept while the driver still writes its last lines: the draws wait for it"
run late "KEPT candidate serving" toggle vllm-jump-test:a7969e71 yes
check "the driver was seen alive and then gone" test ! -e $T/late/alive
check "the draws ran" grepq 'the draws rc=0' $T/late/trial49-kept.log

echo "== 7 the draws fail: said with their code"
DRAW_RC=1 run fails "KEPT candidate serving" no vllm-jump-test:a7969e71 yes
check "the line carries rc=1" grepq 'the draws rc=1 ::' $T/fails/trial49-kept.log
check "rc 1" grepq '^1$' $T/fails/rc

echo "== 8 an empty status file is not a kept trial"
run empty "" no vllm-jump-test:a7969e71 yes
check "said so" grepq "the trial's driver is gone and the candidate is not kept: no status line" $T/empty/trial49-kept.log
check "no draws" test ! -e $T/empty/drawn

echo "== 9 KEPT comes late: the watcher waits while the driver lives, then draws"
run latek "PHASE the arm on the candidate" late vllm-jump-test:a7969e71 yes
check "the KEPT line was read" grepq 'the trial: KEPT candidate serving \(late\)' $T/latek/trial49-kept.log
check "the draws ran after it" grepq 'the draws rc=0 :: prompt_tokens=139242 ttft=16.55 s;' $T/latek/trial49-kept.log

echo "== 10 the script parses"
check "bash -n" bash -n "$S"

echo "== 11 a driver command that ends in an exit cannot end the watcher"
c=$T/exitstub; mkdir -p $c/j $c/out; echo "KEPT candidate serving" > $c/j/trial.status
env RUN=$c D=$c J=$c/j OUT=$c/out POLL=1 GONE_WAIT=1 IMG_CMD="echo vllm-jump-test:a7969e71" HEALTHY_CMD=true DRIVER_CMD='exit 1' \
  DRAW='echo called >> "'$c'/drawn"; true' bash "$S" > $c/run.out 2>&1 < /dev/null
check "rc 0" test $? = 0
check "the draws ran" grepq 'the draws rc=0 ::' $c/trial49-kept.log
rm -rf "$T"
echo "trial49-kept-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
