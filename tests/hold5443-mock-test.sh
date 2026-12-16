#!/bin/bash
# hold5443-mock-test.sh - the busy hold of the trial of 2026-12-17
# (runs/trial-5443-20261216/bench_hold5443.sh) on fixtures: released by its
# file; ended by its end time; a stale release file removed before the hold
# begins; the log's lines; the rig's own end time and the name the host's
# quiet check matches. A stand-in sleep brings the release (the real one
# waits 30 s a turn). Nothing here touches the host or the rig. On any
# machine, a second.
#   usage: tests/hold5443-mock-test.sh [the script]
set -u
S=${1:-$(dirname "$0")/../runs/trial-5443-20261216/bench_hold5443.sh}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/hold5443-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
n() { grep -c . "$1" 2>/dev/null; }
mk() {  # $1 = name: a directory with a stand-in sleep that brings the release
  local c=$T/$1
  mkdir -p "$c/stubs" "$c/d"
  printf '#!/bin/bash\ntouch %s/d/rel\n' "$c" > "$c/stubs/sleep"
  chmod +x "$c/stubs/sleep"
  echo "$c"
}
go() {  # $1 = the case's directory, $2 = END; prints rc
  local c=$1
  PATH="$c/stubs:$PATH" D="$c/d" RELEASE="$c/d/rel" END="$2" LOG="$c/d/log" bash "$S" > "$c/out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 released by the file: on, one turn, off"
c=$(mk release)
rc=$(go $c $(( $(date +%s) + 3600 )))
check "rc 0" test "$rc" = 0
check "two lines in the log" test "$(n $c/d/log)" = 2
grepq "hold on: busy for the host's quiet check until $(TZ=Europe/Moscow date -d "@$(( $(date +%s) + 3600 ))" '+%F %H'):[0-9]{2}:[0-9]{2} MSK or $c/d/rel" $c/d/log; check "said on, with the end time in MSK and the release file" test $? = 0
check "released, not the end time" grepq "hold off: released$" $c/d/log
check "the same two lines on the screen" test "$(n $c/out)" = 2

echo "== 2 the end time is past: off at once, no turn"
c=$(mk endtime)
rc=$(go $c $(( $(date +%s) - 10 )))
check "rc 0" test "$rc" = 0
check "said the end time" grepq "hold off: the end time$" $c/d/log
check "no turn was taken" test ! -e $c/d/rel

echo "== 3 a stale release file is removed before the hold begins"
c=$(mk stale); echo stale > "$c/d/rel"
rc=$(go $c $(( $(date +%s) + 3600 )))
check "rc 0" test "$rc" = 0
check "the stale file did not end it at once: one turn was taken, then released" grepq "hold off: released$" $c/d/log
check "the sleep stand-in wrote it anew" test "$(cat $c/d/rel 2>/dev/null | wc -c)" = 0

echo "== 4 the script's own numbers"
grep -qF "date -d '2026-12-17 07:30:00' +%s" "$S"; check "the end time of the rig: 07:30 MSK of 2026-12-17" test $? = 0
check "the name the host's quiet check matches (bench_)" test "$(basename "$S")" = bench_hold5443.sh
check "the default release file is the night's directory" test "$(grep -cE '^RELEASE=\$\{RELEASE:-\$D/night5443/hold\.release\}$' "$S")" = 1
check "it waits 30 s a turn" test "$(grep -cE 'do sleep 30; done$' "$S")" = 1
bash -n "$S"; check "S bash -n" test $? = 0

echo "hold5443-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
