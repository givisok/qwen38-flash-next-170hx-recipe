#!/bin/bash
# trial44-postwait-mock-test.sh - the waiter that runs the post pass once the
# trial is over and production is back (postwait44.sh, the trial of
# 2026-12-14) on fixtures: the guard's switch ended, the driver's own
# restore, a switch that still runs, production that serves late, an old
# restore line that is not this trial's, a KEPT mark that is no end, no word
# inside the wait, production that never serves, a post pass that fails.
# Every case is a fresh directory; nothing here touches a server, docker or
# the rig. The status lines are written the way the drivers write them: a
# UTC stamp and a space before every line.
#   usage: tests/trial44-postwait-mock-test.sh [the script]
set -u
S=${1:-$(dirname "$0")/../runs/trial-44d1-20261214/postwait44.sh}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t44w-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
line() { echo "$(date -u +%FT%TZ) $*"; }
mk() {  # $1 = name: the case's directory with production serving and no switch running
  local c=$T/$1; mkdir -p "$c/run" "$c/d" "$c/j"
  echo vllm-jump-test:f8d35134 > "$c/img"; echo 200 > "$c/health"; echo no > "$c/switch"
  cat > "$c/post.sh" <<'EOF'
#!/bin/bash
echo "post called at $(date -u +%FT%TZ)" >> "$(dirname "$0")/post.calls"
exit "${POST_RC:-0}"
EOF
  echo "$c"
}
go() {  # $1 = the case's directory, $2.. = more assignments (KEY=VALUE); prints the script's rc
  local c=$1; shift; local rc
  env RUN=$c/run D=$c/d J=$c/j POST=$c/post.sh POLL=1 WAIT="${WAIT_OVERRIDE:-6}" SETTLE_WAIT="${SETTLE_OVERRIDE:-6}" \
    HEALTHY_CMD='[ "$(cat '$c'/health)" = 200 ]' IMG_CMD='cat '$c'/img' SWITCH_CMD='[ "$(cat '$c'/switch)" = runs ]' \
    "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 the guard's switch ended: production serves, the post pass runs once"
c=$(mk guard); ( sleep 1; line "guard on: grace 1500 s" > $c/d/guard.log; line "the window of 1500 s is over: restoring through switch-to.sh" >> $c/d/guard.log; line "the switch ended rc=0" >> $c/d/guard.log ) &
rc=$(go $c); wait
check "rc 0" test "$rc" = 0
check "the post pass ran once" test "$(wc -l < $c/post.calls 2>/dev/null)" = 1
check "said whose word it was" grepq "the guard's switch ended: waiting for production to serve with no switch running" $c/d/postwait44.log
check "the done line" grepq "POSTWAIT DONE: post44.sh rc=0; health 200" $c/d/postwait44.log

echo "== 2 the driver's own restore (the candidate was not kept): the post pass runs"
c=$(mk own); ( sleep 1; line "RESTORED 200 after 3 min" > $c/j/trial.status ) &
rc=$(go $c); wait
check "rc 0" test "$rc" = 0
check "the post pass ran once" test "$(wc -l < $c/post.calls 2>/dev/null)" = 1
check "said so" grepq "the driver's own restore: .*RESTORED 200 after 3 min" $c/d/postwait44.log

echo "== 3 a switch still runs when the word comes: the post pass waits for it"
c=$(mk switching); echo runs > $c/switch; ( sleep 1; line "the switch ended rc=0" > $c/d/guard.log ) &
( sleep 3; echo no > $c/switch ) &
rc=$(go $c); wait
check "rc 0" test "$rc" = 0
check "the post pass ran once" test "$(wc -l < $c/post.calls 2>/dev/null)" = 1
check "not before the switch ended" test "$(stat -c %Y $c/post.calls 2>/dev/null)" -ge "$(stat -c %Y $c/switch)"

echo "== 4 production serves late after the word: the post pass waits for it"
c=$(mk late); echo down > $c/health; ( sleep 1; line "the switch ended rc=0" > $c/d/guard.log ) &
( sleep 3; echo 200 > $c/health ) &
rc=$(go $c); wait
check "rc 0" test "$rc" = 0
check "the post pass ran once" test "$(wc -l < $c/post.calls 2>/dev/null)" = 1

echo "== 5 it is the candidate's image that serves after the word: not production, the post pass is not run"
c=$(mk cand); echo vllm-jump-test:44d15cc4 > $c/img; ( sleep 1; line "the switch ended rc=1" > $c/d/guard.log ) &
rc=$(SETTLE_OVERRIDE=4 go $c); wait
check "rc 1" test "$rc" = 1
check "the post pass did not run" test ! -e $c/post.calls
check "said so, with the image" grepq "production does not serve 4 s after the restore's word: the post pass is not run \(image vllm-jump-test:44d15cc4, health 200\)" $c/d/postwait44.log

echo "== 6 an old restore line and an old switch line (dated a day back) are not this trial's: no word, nothing done"
c=$(mk old); line "RESTORED 200 after 3 min" > $c/j/trial.status; line "the switch ended rc=0" > $c/d/guard.log; touch -d '1 day ago' $c/j/trial.status $c/d/guard.log
rc=$(WAIT_OVERRIDE=3 go $c)
check "rc 0" test "$rc" = 0
check "the post pass did not run" test ! -e $c/post.calls
check "said so" grepq "no restore inside 3 s: nothing done \(production serves: yes\)" $c/d/postwait44.log

echo "== 7 the candidate is kept (KEPT is not an end): no word, nothing done inside the wait"
c=$(mk kept); ( sleep 1; line "KEPT candidate serving (KEEP_NEW=1); rollback = ./run-qwen38fn-jump.sh" > $c/j/trial.status ) &
rc=$(WAIT_OVERRIDE=4 go $c); wait
check "the post pass did not run" test ! -e $c/post.calls
check "said so" grepq "no restore inside 4 s: nothing done" $c/d/postwait44.log

echo "== 8 the post pass fails: its rc is the waiter's, said so"
c=$(mk fails); ( sleep 1; line "the switch ended rc=0" > $c/d/guard.log ) &
rc=$(go $c POST_RC=2); wait
check "rc 2" test "$rc" = 2
check "said so" grepq "POSTWAIT DONE: post44.sh rc=2; health 200" $c/d/postwait44.log

echo "== 9 production does not serve when the waiter starts and nothing comes: it waits (nothing is started by itself)"
c=$(mk down); echo down > $c/health
rc=$(WAIT_OVERRIDE=3 go $c)
check "rc 0" test "$rc" = 0
check "nothing was run" test ! -e $c/post.calls
check "said whether production served" grepq "nothing done \(production serves: no\)" $c/d/postwait44.log

echo "== 10 the start file is the reference of every case"
c=$(mk ref); ( sleep 1; line "the switch ended rc=0" > $c/d/guard.log ) &
rc=$(go $c); wait
check "the reference exists" test -e $c/d/postwait44.start
check "the first line waits" grepq "waiting for production to come back after the trial" $c/d/postwait44.log

rm -rf "$T"
echo "trial44-postwait-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
