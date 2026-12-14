#!/bin/bash
# trial44-probes-mock-test.sh - the probes of a kept candidate on the trial of
# 2026-12-14 (probes44.sh: the four probes through prod-refs.sh, then
# bi_probe.py) on fixtures: the watcher's line (the draws taken, the trial
# ended, the candidate not kept), the serving image, the health, a probes run
# that fails at once or leaves files missing, bi_probe present or not, no word
# from the watcher, a watcher's log older than this script's start. Every case
# is a fresh directory; nothing here touches a server, docker or the rig.
#   usage: tests/trial44-probes-mock-test.sh [the script]
# The watcher's lines are written the way kept44.sh writes them: a UTC stamp
# and a space before every line.
set -u
S=${1:-$(dirname "$0")/../runs/trial-44d1-20261214/probes44.sh}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t44p-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
IMG=vllm-jump-test:44d15cc4
mk() {  # $1 = name: the case's directory (run = RUN, d = D, the stubs written)
  local c=$T/$1; mkdir -p "$c/run" "$c/d"; echo "$c"
}
stubs() {  # $1 = the case's directory: the probes' stand-in and bi_probe's
  cat > "$1/probes.sh" <<'EOF'
#!/bin/bash
# the stand-in of prod-refs.sh: $1 = the output directory (it must exist: the real one refuses a missing one)
MODE=${STUB_MODE:-ok}
echo "called $*" >> "$CALLS"
[ -d "$1" ] || { echo "ABORT: missing directory $1"; exit 1; }
sleep 1
case "$MODE" in
  fast-fail) exit 1 ;;
  partial) for n in retention hermes; do echo x > "$1/prod-$n.out"; done ;;
  *) for n in retention hermes interleave hermes-raw; do echo x > "$1/prod-$n.out"; done ;;
esac
EOF
  cat > "$1/bi.py" <<'EOF'
import os, sys
# the stand-in of bi_probe.py: writes its raw file where --out says, prints its last line
args = sys.argv[1:]
out = args[args.index("--out") + 1] if "--out" in args else "."
os.makedirs(out, exist_ok=True)
open(os.path.join(out, args[0] + ".json"), "w").write("{}")
print("BI-PROBE %s: INVARIANT | decode: mock | split: mock | 1 s" % args[0])
EOF
}
line() { echo "$(date -u +%FT%TZ) $*"; }
wsay() {  # $1 = the case's directory, rest = the watcher's lines: written a second from now, AFTER the script has started (on the rig the watcher's word comes long after this start; a line older than it is not this trial's - case 10)
  local c=$1; shift
  ( sleep 1; for l in "$@"; do line "$l"; done > $c/d/trial49-kept.log ) &
}
go() {  # $1 = the case's directory, $2.. = more assignments (KEY=VALUE); prints the script's rc
  local c=$1; shift; local rc
  env RUN=$c/run D=$c/d O=$c/d/out IMG=$IMG POLL=1 WAIT="${WAIT_OVERRIDE:-120}" MIN_PROBE_S="${MIN_PROBE_S_OVERRIDE:-0}" \
    PROBES=$c/probes.sh BI=$c/bi.py BI_ARGS='cand-mock' HEALTHY_CMD=true IMG_CMD="echo $IMG" CALLS=$c/d/probes.calls \
    "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 the draws taken, the candidate serves: the four probes, then bi_probe"
c=$(mk kept); stubs "$c"; wsay $c "the candidate is kept: the storm draws at K = 4, 6, 8" "the draws rc=0 :: prompt_tokens=139242 ttft=15.8 s"
rc=$(go $c); wait
check "rc 0" test "$rc" = 0
check "the probes' stand-in ran once, on the directory made for it" test "$(wc -l < $c/d/probes.calls 2>/dev/null)" = 1
check "the output directory was made before the probes" grepq "^called $c/d/out/probes " $c/d/probes.calls
check "four outputs" test "$(ls $c/d/out/probes/prod-*.out 2>/dev/null | wc -l)" = 4
check "said the count" grepq "the four probes rc=0 in [0-9]+ s, 4 output file\(s\)" $c/d/probes44.log
check "no FAILED" notgrepq "FAILED" $c/d/probes44.log
check "no probes.failed file" test ! -e $c/d/out/probes.failed
check "bi_probe ran (its raw file, its last line relayed)" test -e $c/d/out/bi/cand-mock.json
check "bi_probe's line relayed" grepq "BI-PROBE cand-mock: INVARIANT" $c/d/probes44.log
check "done line" grepq "probes done: health 200" $c/d/probes44.log
check "the first line waits for the watcher" grepq "waiting for the draws of kept44.sh" $c/d/probes44.log

echo "== 2 the trial ended without keeping the candidate: no probes"
c=$(mk ended); stubs "$c"; wsay $c "the trial ended without keeping the candidate: RESTORED 200 after 3 min"
rc=$(go $c); wait
check "rc 0" test "$rc" = 0
check "the stand-in did not run" test ! -e $c/d/probes.calls
check "said so" grepq "no kept candidate to probe: this one leaves" $c/d/probes44.log
check "bi_probe did not run" test ! -e $c/d/out/bi/cand-mock.json

echo "== 3 the driver is gone and nothing was kept: no probes"
c=$(mk gone); stubs "$c"; wsay $c "the trial's driver is gone and the candidate is not kept: PHASE gpu tests"
rc=$(go $c); wait
check "the stand-in did not run" test ! -e $c/d/probes.calls
check "said so" grepq "no kept candidate to probe" $c/d/probes44.log

echo "== 4 kept, but it is not the candidate that serves: no probes"
c=$(mk other); stubs "$c"; wsay $c "the draws rc=0 :: "
rc=$(go $c IMG_CMD='echo vllm-jump-test:f8d35134'); wait
check "the stand-in did not run" test ! -e $c/d/probes.calls
check "said so" grepq "not the candidate that serves \(vllm-jump-test:f8d35134\): no probes" $c/d/probes44.log

echo "== 5 kept, but nothing serves: no probes"
c=$(mk sick); stubs "$c"; wsay $c "the draws rc=0 :: "
rc=$(go $c HEALTHY_CMD=false); wait
check "the stand-in did not run" test ! -e $c/d/probes.calls
check "said so" grepq "nothing serves: no probes" $c/d/probes44.log

echo "== 6 the probes fail at once (rc 1 in about a second): FAILED is said, the file is left, bi_probe still runs"
c=$(mk fastfail); stubs "$c"; wsay $c "the draws rc=0 :: "
rc=$(go $c STUB_MODE=fast-fail MIN_PROBE_S_OVERRIDE=5); wait
check "rc 0 (the script ends; the guard is the one that restores)" test "$rc" = 0
check "FAILED is said with rc, seconds and files" grepq "FAILED: the four probes did not all run \(rc=1, [0-9]+ s, 0 of 4 files\)" $c/d/probes44.log
check "the file probes.failed is left" test -e $c/d/out/probes.failed
check "bi_probe still ran" test -e $c/d/out/bi/cand-mock.json

echo "== 7 the probes leave two of four outputs: FAILED"
c=$(mk partial); stubs "$c"; wsay $c "the draws rc=0 :: "
rc=$(go $c STUB_MODE=partial); wait
check "FAILED is said" grepq "FAILED: the four probes did not all run \(rc=0, [0-9]+ s, 2 of 4 files\)" $c/d/probes44.log
check "the file probes.failed is left" test -e $c/d/out/probes.failed

echo "== 8 bi_probe is not there: said so, the probes are taken"
c=$(mk nobi); stubs "$c"; wsay $c "the draws rc=0 :: "
rc=$(go $c BI=$c/nowhere.py); wait
check "the four outputs" test "$(ls $c/d/out/probes/prod-*.out 2>/dev/null | wc -l)" = 4
check "said so" grepq "bi_probe.py is not at .*: not run" $c/d/probes44.log
check "no FAILED" notgrepq "FAILED" $c/d/probes44.log

echo "== 9 no word from the watcher inside the wait: nothing touched"
c=$(mk silent); stubs "$c"
rc=$(WAIT_OVERRIDE=3 go $c)
check "rc 0" test "$rc" = 0
check "said so" grepq "no word from the watcher after 3 s: no probes, nothing touched" $c/d/probes44.log
check "the stand-in did not run" test ! -e $c/d/probes.calls

echo "== 10 the watcher's lines are older than this script's start: they are not this trial's"
c=$(mk old); stubs "$c"; line "the draws rc=0 :: " > $c/d/trial49-kept.log; touch -d '1 day ago' $c/d/trial49-kept.log
rc=$(WAIT_OVERRIDE=3 go $c)
check "the stand-in did not run" test ! -e $c/d/probes.calls
check "said so" grepq "no word from the watcher after 3 s" $c/d/probes44.log

echo "== 11 the watcher speaks late (two seconds after the start): the probes go then"
c=$(mk late); stubs "$c"
( sleep 2; line "the draws rc=0 :: " > $c/d/trial49-kept.log ) &
rc=$(go $c); wait
check "the four outputs" test "$(ls $c/d/out/probes/prod-*.out 2>/dev/null | wc -l)" = 4
check "no FAILED" notgrepq "FAILED" $c/d/probes44.log

echo "== 12 the start file is written at the start (the reference of every case)"
c=$(mk ref); stubs "$c"; wsay $c "the draws rc=0 :: "
rc=$(go $c); wait
check "the reference exists" test -e $c/d/probes44.start
check "the watcher's line is relayed" grepq "the watcher: .*the draws rc=0" $c/d/probes44.log

rm -rf "$T"
echo "trial44-probes-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
