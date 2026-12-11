#!/bin/bash
# switch-post-mock-test.sh - the usual set after a base switch
# (switch-post.sh, 2026-12-11) on fixtures: the serving image and the health
# (the two refusals), and the order of the four steps with their commands.
# Every case is a fresh directory; nothing here touches a server, docker or
# the rig.
#   usage: tests/switch-post-mock-test.sh [the script]   (default:
#          SWITCH_POST or ./)
set -u
S=${1:-${SWITCH_POST:-$(dirname "$0")/../runs/pyspy-window-20261211/switch-post.sh}}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/swp-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
n() { cat "$1" 2>/dev/null | wc -l | tr -d ' '; }
mk() {  # $1 = name: the case's directory with the kit's stand-ins (each writes its name into calls) and after.sh's stand-in
  local c=$T/$1 k=$T/$1/kit; mkdir -p "$c/kit" "$c/run" "$c/a796"
  for f in prod-refs.sh w46-lane.sh w46-draws.sh; do echo "echo $f \$* >> '$c/calls'" > "$k/$f"; done
  echo "echo '2026-12-11T04:00:00Z   baseline -> this boot, code1 (code): identical' >> '$c/a796/after.log'; echo after >> '$c/calls'" > "$c/a796/after.sh"
  echo "$c"
}
go() {  # $1 = the case's directory; prints the script's rc
  local c=$1; shift
  env RUN=$c/run D=$c/a796 W=$c/w46 HERE=$c/kit YML=$c/run/cand.yml LOG=$c/post.log \
    IMG_CMD='echo vllm-jump-test:a7969e71' HEALTHY_CMD=true "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 the new image serves: the four steps in their order, each with its command"
c=$(mk all); rc=$(go $c)
check "rc 0" test "$rc" = 0
check "the four steps in order: after, probes, lanes, draws" test "$(sed -E 's/ .*//; s/\.sh//' $c/calls | tr '\n' ' ')" = "after prod-refs w46-lane w46-draws "
check "prod-refs gets the new image, the probes' directory and the new config" grepq "prod-refs.sh $c/a796/probes $c/run/cand.yml" $c/calls
check "the lane pass gets its directory" grepq "w46-lane.sh $c/a796/lane" $c/calls
check "the draws at K = 4, 6, 8 with the storm" grepq "w46-draws.sh $c/a796/draws 4 6:540000 8:540000" $c/calls
check "four rc lines and the two summaries" test "$(grep -cE 'Z (after\.sh|prod-refs|the lane pass|the draws) rc=' $c/post.log)" = 4
check "the logprobs' summary is repeated, corpus by corpus" grepq "the logprobs: code1: identical" $c/post.log

echo "== 2 nothing serves: no step runs"
c=$(mk sick); rc=$(go $c HEALTHY_CMD=false)
check "rc 1" test "$rc" = 1
check "said so" grepq "ABORT: nothing serves: the post checks are not run" $c/post.log
check "no step ran" test ! -e $c/calls

echo "== 3 another image serves: no step runs"
c=$(mk other); rc=$(go $c IMG_CMD='echo vllm-jump-test:f8d35134')
check "rc 1" test "$rc" = 1
check "said so" grepq "ABORT: the serving container is on vllm-jump-test:f8d35134, not on vllm-jump-test:a7969e71" $c/post.log
check "no step ran" test ! -e $c/calls

echo "== 4 a step that fails does not stop the others: its code is in the log"
c=$(mk fails)
echo "echo w46-lane.sh >> '$c/calls'; false" > $c/kit/w46-lane.sh
rc=$(go $c)
check "rc 0: the set is read as a whole" test "$rc" = 0
check "the lanes' rc=1 is said" grepq "the lane pass rc=1 in" $c/post.log
check "the draws ran after the failed lanes" test "$(tail -n 1 $c/calls | sed 's/ .*//')" = w46-draws.sh

echo "== 5 the script parses"
check "bash -n" bash -n "$S"

rm -rf "$T"
echo "switch-post-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
