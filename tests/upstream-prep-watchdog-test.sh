#!/bin/bash
# upstream-prep-watchdog-test.sh - the watchdog, the second look and suites()
# of scripts/upstream-prep.sh on stubs, on any machine (no docker, no rig).
# The functions are taken from the script itself (awk ranges), everything they
# read is a stub (anon, the PLE holder's status, the server's load and request
# counter, /health, docker - a stand-in on PATH), and `sleep` is 20 ms, so a
# 30-second rule is 15 iterations and the ten-minute one about 285.
# base-trial.sh is a stand-in too: it writes logs in pytest's -q form (as in
# the 2026-12-05 logs of the rig) and either ends, hangs, or stops before the
# suites; asked with AGAIN_ONLY, it writes the second look's logs.
#
# What it holds down (each a scenario): the watchdog never trips on a quiet
# server; it stops the whole set - the container and base-trial.sh - at the
# first of: a request running or waiting for 30 s, three requests finished in
# 30 s or in ten minutes, anon within GUARD_STOP_GIB of the holder's line (the
# line is read every sample), the holder no longer locked (said first), /health
# failing twice; one canary request, or two requests in 30 s or in ten minutes,
# or /health lost once, do not trip it. And for suites(): a completed set is
# counted, the two suites of the fork on the stock tree are named as expected,
# a suite without a summary line or with nothing collected is named as broken,
# and every stop is "WATCH STOPPED", never a verdict. And the second look: ids
# that fail on the fork tree and not on the stock one are run once more there,
# and only what fails again counts - two that pass the second time leave 0, one
# that fails again leaves 1 with its id, a second run that dies keeps its ids
# counted and is named.
# usage: tests/upstream-prep-watchdog-test.sh [<path to scripts/upstream-prep.sh>]
# Exit status 0 when every scenario passes (28). About 50 s.
# KEEP=1 leaves its temporary directory for a look.
set -u
SRC=${1:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/scripts/upstream-prep.sh}
T=$(mktemp -d /tmp/wdtest.XXXXXX)
trap '[ -n "${KEEP:-}" ] || rm -rf "$T"' EXIT
fails=0
ok()  { echo "ok   $1"; }
bad() { echo "FAIL $1${2:+ :: $2}"; fails=$((fails + 1)); }

eval "$(awk '/^say\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^stop\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^watchdog\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^suites\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^last_mark\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^bt_stamp\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^only_ids\(\) \{/,/^\}/' "$SRC")"
eval "$(awk '/^pass_bt\(\) \{/,/^\}/' "$SRC")"
declare -F say > /dev/null && declare -F stop > /dev/null && declare -F watchdog > /dev/null && declare -F suites > /dev/null \
  || { echo "the functions were not extracted"; exit 2; }

ticks() { wc -l < "$SLEEP_LOG" 2>/dev/null | tr -d ' ' || echo 0; }
sleep() { echo x >> "$SLEEP_LOG"; [ "$(ticks)" -lt 4000 ] || kill -TERM "$BASHPID"; command sleep 0.02; }
anon_gib()     { echo "${ANON_V:-11.90}"; }
ple_field()    { case "$1" in anon_max) echo "${AMAX_V:-17.14}" ;; state) echo "${PSTATE_V:-locked}" ;; esac; }
ple_state()    { echo "${PSTATE_V:-locked}"; }
ple_pct()      { echo "table resident 47.68/47.68 GiB (100%)"; }
load()         { echo "${LOAD_V:-0}"; }
reqs()         { echo $(( 1000 + $(ticks) * ${DR_V:-0} )); }
health()       { echo "${HEALTH_V:-200}"; }
health_quick() { echo "${HEALTH_V:-200}"; }
mkdir -p "$T/binpath"
cat > "$T/binpath/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$DOCKER_CALLS"
[ "$1" = ps ] && echo fakeid
exit 0
EOF
chmod +x "$T/binpath/docker"
export DOCKER_CALLS=$T/docker.calls PATH="$T/binpath:$PATH"
relocks_since() { echo 0; }

marks() { ls "$D" | grep -E '^watchdog\.' | grep -v '\.stop$' | sort | tr '\n' ' '; }
calls() { tr '\n' ';' < "$T/docker.calls"; }
# one scenario of the watchdog alone: it runs until the stop file (written once
# the loop has turned $2 times) or until it trips; $T/out tells what happened
wd() {  # name turns [stub overrides…]
  local name=$1 turns=$2; shift 2
  : > "$T/docker.calls"
  ( set +e
    D=$T/$name; mkdir -p "$D"; export SLEEP_LOG=$D/ticks; : > "$SLEEP_LOG"
    LOG=$D/log; S=$D/status; DRY=0; AMAX=17.14; GUARD_STOP_GIB=0.7; NEW_IMAGE=vllm-jump-test:abcdef12; LAST=""; DONE=0
    eval "$*"
    watchdog & w=$!
    while [ "$(ticks)" -lt "$turns" ] && kill -0 "$w" 2> /dev/null; do :; done
    touch "$D/watchdog.stop"
    wait "$w" 2> /dev/null
    { echo "wd rc=$?"; echo "marks: $(marks)"; echo "calls: $(calls)"; echo "ticks: $(ticks)"
      echo "said: $(grep -E 'SUITES:' "$S" | cut -d' ' -f2- | tr '\n' ';')"; } > "$T/out"
  )
}
has() { grep -qF -- "$1" "$T/out"; }
q()   { grep -qE -- "$1" "$T/out"; }
# A quiet: nothing ever
wd A 60; cat "$T/out"
has 'wd rc=0' && has 'marks: ' && has 'calls: ' && has 'said: ' \
  && ok "A quiet server, locked holder: the watchdog never trips" || bad "A" "$(tr '\n' '|' < "$T/out")"
# B in use again: one request running all along (30 s = 15 samples)
/bin/sleep 60 & bt=$!
wd B 4000 "LOAD_V=1; BT=$bt"
alive=no; kill -0 "$bt" 2> /dev/null && alive=yes; kill "$bt" 2> /dev/null
cat "$T/out"
has 'wd rc=0' && has 'marks: watchdog.traffic ' && [ "$alive" = no ] \
  && has 'calls: docker ps -q --filter ancestor=vllm-jump-test:abcdef12;docker kill fakeid;' \
  && has 'said: SUITES: the server is in use again (load 1, 0 request(s) finished in the last 30 s, 0 in the last 10 min) - the suites are stopped;' \
  && ok "B a request running for 30 s: the container and base-trial.sh stopped" || bad "B (alive=$alive)" "$(tr '\n' '|' < "$T/out")"
# C in use again: three finished in 30 s, nothing running (one finishes a sample: 15 by the 16th)
wd C 4000 "DR_V=1"; cat "$T/out"
has 'wd rc=0' && has 'marks: watchdog.traffic ' && has 'said: SUITES: the server is in use again (load 0, 15 request(s) finished in the last 30 s, 0 in the last 10 min) - the suites are stopped;' \
  && ok "C requests finishing one a sample, load 0 between them: stopped" || bad "C" "$(tr '\n' '|' < "$T/out")"
# D one canary: one request running 10 samples, one finished - not use
wd D 60 'load() { t=$(ticks); if [ "$t" -ge 5 ] && [ "$t" -lt 15 ]; then echo 1; else echo 0; fi; }
          reqs() { t=$(ticks); echo $(( 1000 + $( [ "$t" -ge 20 ] && echo 1 || echo 0 ) )); }'; cat "$T/out"
has 'wd rc=0' && has 'marks: ' && has 'calls: ' \
  && ok "D one canary request: never trips" || bad "D" "$(tr '\n' '|' < "$T/out")"
# E two finished in 30 s: not use (the rule says three)
wd E 60 'reqs() { t=$(ticks); echo $(( 1000 + $( [ "$t" -ge 5 ] && echo 1 || echo 0 ) + $( [ "$t" -ge 12 ] && echo 1 || echo 0 ) )); }'; cat "$T/out"
has 'marks: ' && ok "E two requests in 30 s: not use" || bad "E" "$(tr '\n' '|' < "$T/out")"
# N2 someone at work: one request every four minutes (80 samples) - three in ten minutes, never three in thirty seconds: use
wd N2 4000 'reqs() { t=$(ticks); echo $(( 1000 + $( [ "$t" -ge 10 ] && echo 1 || echo 0 ) + $( [ "$t" -ge 90 ] && echo 1 || echo 0 ) + $( [ "$t" -ge 170 ] && echo 1 || echo 0 ) )); }'; cat "$T/out"
has 'marks: watchdog.traffic ' && has 'said: SUITES: the server is in use again (load 0, 0 request(s) finished in the last 30 s, 3 in the last 10 min) - the suites are stopped;' \
  && ok "N2 three requests in ten minutes, none in the last thirty seconds: use" || bad "N2" "$(tr '\n' '|' < "$T/out")"
# N3 two in ten minutes: not use
wd N3 400 'reqs() { t=$(ticks); echo $(( 1000 + $( [ "$t" -ge 10 ] && echo 1 || echo 0 ) + $( [ "$t" -ge 90 ] && echo 1 || echo 0 ) )); }'; cat "$T/out"
has 'marks: ' && ok "N3 two requests in ten minutes: not use" || bad "N3" "$(tr '\n' '|' < "$T/out")"
# F2 three finished in 30 s but spread out: use
wd F2 60 'reqs() { t=$(ticks); echo $(( 1000 + $( [ "$t" -ge 3 ] && echo 1 || echo 0 ) + $( [ "$t" -ge 9 ] && echo 1 || echo 0 ) + $( [ "$t" -ge 14 ] && echo 1 || echo 0 ) )); }'; cat "$T/out"
has 'marks: watchdog.traffic ' && has 'said: SUITES: the server is in use again (load 0, 3 request(s) finished in the last 30 s, 0 in the last 10 min)' \
  && ok "F2 three requests in 30 s: use" || bad "F2" "$(tr '\n' '|' < "$T/out")"
# G anon near the line
wd G 4000 "ANON_V=16.50"; cat "$T/out"
has 'wd rc=0' && has 'marks: watchdog.tripped ' && has 'docker kill fakeid;' \
  && has 'said: SUITES: anon 16.50 GiB is within 0.7 of the guard line 17.14 GiB - the suites are stopped;' \
  && ok "G anon within GUARD_STOP_GIB of the line: stopped" || bad "G" "$(tr '\n' '|' < "$T/out")"
# H anon at the line less 0.74, all else quiet
wd H 60 "ANON_V=16.40"; cat "$T/out"
has 'marks: ' && ok "H anon at the line less 0.74: not tripped" || bad "H" "$(tr '\n' '|' < "$T/out")"
# I the holder unlocked wins over the rest
wd I 4000 "PSTATE_V=unlocking; LOAD_V=1; HEALTH_V=000; ANON_V=16.50"; cat "$T/out"
has 'wd rc=0' && has 'marks: watchdog.released ' && has 'said: SUITES: the PLE holder is no longer locked (anon 16.50 GiB) - the suites are stopped;' \
  && ok "I the holder no longer locked: stopped, and said first" || bad "I" "$(tr '\n' '|' < "$T/out")"
# J health lost twice
wd J 4000 "HEALTH_V=000"; cat "$T/out"
has 'wd rc=0' && has 'marks: watchdog.health ' && has "said: SUITES: production's /health answers 000 instead of 200 (twice in a row) - the suites are stopped;" \
  && ok "J /health failing twice: stopped" || bad "J" "$(tr '\n' '|' < "$T/out")"
# K health lost once
wd K 60 'health_quick() { [ "$(ticks)" = 0 ] && echo 000 || echo 200; }'; cat "$T/out"
has 'marks: ' && ok "K /health lost once: not stopped" || bad "K" "$(tr '\n' '|' < "$T/out")"
# L the peak is kept
wd L 60 'anon_gib() { t=$(ticks); if [ "$t" -ge 5 ] && [ "$t" -le 9 ]; then echo 13.25; else echo 11.90; fi; }'
[ "$(cat "$T/L/anon.peak")" = 13.25 ] && ok "L the anon peak is remembered (13.25)" || bad "L" "$(cat "$T/L/anon.peak")"
# M the line moved down (the holder recomputes it): the watchdog follows it
wd M 4000 'anon_gib() { echo 16.30; }; ple_field() { case "$1" in anon_max) t=$(ticks); if [ "$t" -ge 10 ]; then echo 16.90; else echo 17.14; fi ;; state) echo locked ;; esac; }'; cat "$T/out"
has 'wd rc=0' && has 'marks: watchdog.tripped ' && has 'said: SUITES: anon 16.30 GiB is within 0.7 of the guard line 16.90 GiB' \
  && ok "M the guard line read every sample: a lower line trips at a lower anon" || bad "M" "$(tr '\n' '|' < "$T/out")"

# ------------------------------------------------------------- suites()
BIN=$T/bin; mkdir -p "$BIN"
cat > "$BIN/base-trial.sh" <<'EOF'
#!/bin/bash
# a stand-in for base-trial.sh in SUITES_ONLY mode; its mode is a file beside it.
# The logs are in pytest's -q form (the 2026-12-05 logs of the rig).
mode=$(cat "$(dirname "$0")/fake.mode")
mkdir -p "$J/suites"
ts() { date -u +%FT%TZ; }
sum() { printf '%s\n' "$1 in 10.00s (0:00:10)"; }
if [ -n "${AGAIN_ONLY:-}" ]; then      # the second look: one tree, the suites named
  for n in parser core-cache sched spec qwen4exp config fork fork-interp; do
    [[ "$n" =~ $AGAIN_ONLY ]] || continue
    case "$mode" in
      repro)         { sum "1 failed, 100 passed"; echo "FAILED tests/x.py::a - AssertionError"; } > "$J/suites/again-FAKE-$n.log" ;;
      twosuites)      { sum "1 failed, 100 passed"; echo "FAILED tests/x.py::a - ValueError: the interval"; } > "$J/suites/again-FAKE-$n.log" ;;
      again-broken)  echo Killed > "$J/suites/again-FAKE-$n.log" ;;
      *)             sum "100 passed" > "$J/suites/again-FAKE-$n.log" ;;
    esac
  done
  echo "$(ts) PREFLIGHT ok" > "$J/trial-FAKE.status"; echo "$(ts) AGAIN done" >> "$J/trial-FAKE.status"; exit 0
fi
stock6() { for n in parser core-cache sched spec qwen4exp config; do sum "100 passed, 3 warnings" > "$J/suites/stock-FAKE-$n.log"; done; }
fork8()  { for n in parser core-cache sched spec qwen4exp config fork fork-interp; do sum "$1" > "$J/suites/fork-FAKE-$n.log"; done; }
theirs() {   # the fork's own two suites on the stock tree: not all their files are there
  printf 'ERROR: file or directory not found: tests/models/qwen4_exp/test_ple.py\n' > "$J/suites/stock-FAKE-fork.log"
  sum "5 failed, 100 passed" >> "$J/suites/stock-FAKE-fork.log"
  printf 'ERROR: file or directory not found: tests/models/qwen4_exp/test_qsa_topk_tiefix.py\n\n\n' > "$J/suites/stock-FAKE-fork-interp.log"
  printf 'no tests ran in 0.00s\n' >> "$J/suites/stock-FAKE-fork-interp.log"; }
compare() { printf '== fork\n   failing ids only on the fork: %s; fixed by the fork: 0\n%bTOTAL failing ids only on the fork: %s\n' "$1" "$2" "$1" > "$J/suites/compare-FAKE.txt"; }
[ "$mode" = hang ] || sleep 1.5      # the real one takes an hour: the watchdog must pass its window
case "$mode" in
  ok)      stock6; theirs; fork8 "18 failed, 291 passed, 127 skipped, 1 warning"
           printf 'TOTAL failing ids only on the fork: 0\n' > "$J/suites/compare-FAKE.txt"
           echo "$(ts) PREFLIGHT ok" > "$J/trial-FAKE.status"; echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 0" >> "$J/trial-FAKE.status"; exit 0 ;;
  twosuites)   # one id fails on the fork tree only, in two suites that collect the same file
           stock6; theirs; fork8 "100 passed"
           for n in parser sched; do { sum "1 failed, 100 passed"; echo "FAILED tests/x.py::a - ValueError: the interval"; } > "$J/suites/fork-FAKE-$n.log"; done
           compare 2 '     NEW tests/x.py::a\n     NEW tests/x.py::a\n'
           echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 2" > "$J/trial-FAKE.status"; exit 0 ;;
  flaky|repro|again-broken)   # two ids fail on the fork tree only in the parser suite
           stock6; theirs; fork8 "100 passed"
           { sum "2 failed, 100 passed"; echo "FAILED tests/x.py::a - AssertionError"; echo "FAILED tests/y.py::b - assert 1 == 2"; } > "$J/suites/fork-FAKE-parser.log"
           compare 2 '     NEW tests/x.py::a\n     NEW tests/y.py::b\n'
           echo "$(ts) PREFLIGHT ok" > "$J/trial-FAKE.status"; echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 2" >> "$J/trial-FAKE.status"; exit 0 ;;
  clean)   stock6; theirs; fork8 "100 passed"
           printf 'TOTAL failing ids only on the fork: 0\n' > "$J/suites/compare-FAKE.txt"
           echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 0" > "$J/trial-FAKE.status"; exit 0 ;;
  half)    stock6; theirs; fork8 "100 passed"                   # one fork suite died: no summary line
           printf 'Killed\n' > "$J/suites/fork-FAKE-fork.log"
           printf 'TOTAL failing ids only on the fork: 0\n' > "$J/suites/compare-FAKE.txt"
           echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 0" > "$J/trial-FAKE.status"; exit 0 ;;
  notests) stock6; theirs; fork8 "100 passed"                   # a stock suite with nothing collected
           printf 'no tests ran in 0.00s\n' > "$J/suites/stock-FAKE-sched.log"
           printf 'TOTAL failing ids only on the fork: 0\n' > "$J/suites/compare-FAKE.txt"
           echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 0" > "$J/trial-FAKE.status"; exit 0 ;;
  stockonly) stock6; theirs; fork8 "100 passed"                 # the fork's own suite on the stock tree really broke
           printf 'Killed\n' > "$J/suites/stock-FAKE-fork-interp.log"
           printf 'TOTAL failing ids only on the fork: 0\n' > "$J/suites/compare-FAKE.txt"
           echo "$(ts) SUITES done in 3 min: TOTAL failing ids only on the fork: 0" > "$J/trial-FAKE.status"; exit 0 ;;
  hang)    echo "$(ts) PREFLIGHT ok" > "$J/trial-FAKE.status"; exec /bin/sleep 120 ;;
  abort)   echo "$(ts) ABORT missing /x" > "$J/trial-FAKE.status"; exit 1 ;;
esac
EOF
# one scenario of suites(): $1 = name, $2 = the stand-in's mode, the rest sets up.
# A stop ends the scenario's shell from inside suites(), so its result is written by the exit trap.
sw() {  # name mode [stub overrides…]
  local name=$1 mode=$2; shift 2
  echo "$mode" > "$BIN/fake.mode"
  : > "$T/docker.calls"
  ( set +e
    D=$T/$name; mkdir -p "$D"; export SLEEP_LOG=$D/ticks; : > "$SLEEP_LOG"
    LOG=$D/log; S=$D/status; DRY=0; AMAX=17.14; ANON0=11.90; PLE0="table resident 47.68/47.68 GiB (100%)"; GUARD_STOP_GIB=0.7
    NEW_IMAGE=vllm-jump-test:abcdef12; NEW_BASE=0123456789abcdef0123456789abcdef01234567; STOCK=/nowhere/stock; FORK=/nowhere/fork
    CAP=3g; T_RUN=$(date -u +%FT%R); LAST=""; DONE=0; WATCHDOG=""; BT=""
    SUITES_RC=0; SUITES_MIN=0; SUITES_LAST=""; SUITES_TOTAL="?"; SUITES_NEW=""; SUITES_NOTRUN=""; SUITES_NOTE=""; SUITES_PEAK=; SUITES_FLAKY=0; SUITES_FLAKYNOTE=""; SUITES_RUNS=0; RUNSNOTE=""; SUITES_RESUMED=0; RESUMENOTE=""; BT_STAMP=""
    eval "$*"
    trap 'rc=$?; { echo "suites rc=$rc SUITES_TOTAL=$SUITES_TOTAL SUITES_RC=$SUITES_RC SUITES_NOTRUN=$SUITES_NOTRUN SUITES_NOTE=$SUITES_NOTE"
                    echo "last: $(tail -n 1 "$S" | cut -d" " -f2-)"; echo "status: $(cut -d" " -f2- "$S" | tr "\n" "|")"; echo "calls: $(calls)"; } > "$T/out"' EXIT
    suites
  )
}
sw N ok; cat "$T/out"
has 'suites rc=0 SUITES_TOTAL=0 SUITES_RC=0 SUITES_NOTRUN= SUITES_NOTE= stock/fork-interp stock/fork' \
  && has 'last: SUITES done in 0 min: failing ids only on the fork: 0 test(s) (none listed); suites with a missing or broken run: none; on the stock tree, as expected (the tests of the fork are not all there): stock/fork-interp stock/fork; anon peak 11.90 GiB of the line 17.14 (start 11.90); the guard never reached, the server quiet and well throughout; the comparison: ' \
  && q 'the comparison: .*/base-trial/[0-9]{8}T[0-9]{6}Z/suites/compare-FAKE.txt$' \
  && ok "N the suites to the end on a quiet server: nothing fails only on the fork, no second look, no stop" || bad "N" "$(tr '\n' '|' < "$T/out")"
sw O flaky; cat "$T/out"
has 'suites rc=0 SUITES_TOTAL=0 ' \
  && has 'status: SUITES: the CPU suites of base-trial.sh, stock then fork, one container at a time (cap 3g, cpus 10); the watchdog is on: the PLE guard line, the server quiet, production'"'"'s health|SUITES: 2 test id(s) fail on the fork tree and not on the stock one, in: parser - run once more there (base-trial.sh AGAIN_ONLY)|SUITES: the second look: 0 of the 2 suite entries fail again (0 test(s)), 2 did not|SUITES done in 0 min: failing ids only on the fork: 0 test(s) (none listed); 0 of the 2 suite entries failing again on the second run; 2 did not repeat on the second run; suites with a missing or broken run: none;' \
  && ok "O two ids failing on the fork tree only once: the second look clears them, 0" || bad "O" "$(tr '\n' '|' < "$T/out")"
sw O2 repro; cat "$T/out"
has 'suites rc=0 SUITES_TOTAL=1 ' && has 'SUITES: the second look: 1 of the 2 suite entries fail again (1 test(s)), 1 did not' \
  && has 'last: SUITES done in 0 min: failing ids only on the fork: 1 test(s) (tests/x.py::a ); 1 of the 2 suite entries failing again on the second run; 1 did not repeat on the second run; suites with a missing or broken run: none;' \
  && ok "O2 one of the two fails again: it is the port's - 1, the id named" || bad "O2" "$(tr '\n' '|' < "$T/out")"
sw O3 again-broken; cat "$T/out"
has 'suites rc=0 SUITES_TOTAL=2 SUITES_RC=0 SUITES_NOTRUN= again/parser SUITES_NOTE= stock/fork-interp stock/fork' \
  && has 'failing ids only on the fork: 2 test(s) (tests/x.py::a tests/y.py::b ); 2 of the 2 suite entries failing again on the second run; suites with a missing or broken run: again/parser;' \
  && ok "O3 the second run of a suite dies: both ids stay counted and the suite is named (again/parser)" || bad "O3" "$(tr '\n' '|' < "$T/out")"
sw O4 twosuites; cat "$T/out"
has 'suites rc=0 SUITES_TOTAL=1 ' && has 'SUITES: the second look: 2 of the 2 suite entries fail again (1 test(s)), 0 did not' \
  && has 'last: SUITES done in 0 min: failing ids only on the fork: 1 test(s) (tests/x.py::a ); 2 of the 2 suite entries failing again on the second run; suites with a missing or broken run: none;' \
  && ok "O4 one test collected by two suites, failing again in both: 1 test, 2 suite entries" || bad "O4" "$(tr '\n' '|' < "$T/out")"
sw P half; cat "$T/out"
has 'suites rc=0 SUITES_TOTAL=0 SUITES_RC=0 SUITES_NOTRUN= fork/fork ' && ok "P a fork suite without a summary line is named (fork/fork)" || bad "P" "$(tr '\n' '|' < "$T/out")"
sw Q notests; cat "$T/out"
has 'SUITES_NOTRUN= stock/sched ' && ok "Q a stock suite that collected nothing is named (stock/sched)" || bad "Q" "$(tr '\n' '|' < "$T/out")"
sw Q2 stockonly; cat "$T/out"
has 'SUITES_NOTRUN= stock/fork-interp ' && ok "Q2 a fork suite of the stock tree with no summary line at all is named (stock/fork-interp)" || bad "Q2" "$(tr '\n' '|' < "$T/out")"
sw R hang "LOAD_V=1"; cat "$T/out"
has 'suites rc=1 ' && has 'last: WATCH STOPPED: the suites are stopped after 0 min, not judged: the server was in use again; base-trial.sh rc=143, its last mark: PREFLIGHT ok' \
  && has 'docker kill fakeid;' && ! pgrep -fx '/bin/sleep 120' > /dev/null \
  && ok "R the server in use mid-suites: the whole set stopped at once, a stop not a verdict, the stand-in is dead" || bad "R" "$(tr '\n' '|' < "$T/out") sleepers=$(pgrep -fx '/bin/sleep 120' | tr '\n' ' ')"
sw S hang "PSTATE_V=relocking"; cat "$T/out"
has 'suites rc=1 ' && has 'last: WATCH STOPPED: the suites are stopped after 0 min, not judged: the PLE holder released its lock during the suites (anon peak 11.90 GiB of the line 17.14; the table now table resident 47.68/47.68 GiB (100%), the holder relocking); base-trial.sh rc=143, its last mark: PREFLIGHT ok' \
  && has 'MEASURES (a stop after 0 min of suites): anon start 11.90, peak 11.90, end 11.90 GiB of the line 17.14' \
  && ok "S the holder unlocked mid-suites: stopped at once, with the measures" || bad "S" "$(tr '\n' '|' < "$T/out")"
sw T hang "HEALTH_V=000"; cat "$T/out"
has "last: WATCH STOPPED: the suites are stopped after 0 min, not judged: production's /health stopped answering 200; base-trial.sh rc=143" \
  && ok "T production's health lost mid-suites: stopped at once" || bad "T" "$(tr '\n' '|' < "$T/out")"
sw U hang "ANON_V=16.50"; cat "$T/out"
has 'last: WATCH STOPPED: the suites are stopped after 0 min, not judged: anon came within 0.7 GiB of the PLE guard line (peak 16.50 GiB of 17.14); base-trial.sh rc=143' \
  && ok "U anon near the guard line mid-suites: stopped at once" || bad "U" "$(tr '\n' '|' < "$T/out")"
sw V abort; cat "$T/out"
has 'suites rc=1 ' && has 'last: WATCH STOPPED: the CPU suites did not run: ABORT missing /x' \
  && ok "V base-trial.sh stopped before the suites: WATCH STOPPED, the mark without its timestamp" || bad "V" "$(tr '\n' '|' < "$T/out")"
sw W hang "DR_V=1"; cat "$T/out"
has 'suites rc=1 ' && has 'the server was in use again; base-trial.sh rc=143' \
  && ok "W requests finishing three in 30 s mid-suites: stopped at once" || bad "W" "$(tr '\n' '|' < "$T/out")"
echo "$fails failure(s)"
exit $(( fails > 0 ))
