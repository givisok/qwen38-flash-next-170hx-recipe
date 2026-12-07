#!/bin/bash
# base-trial-resume-test.sh - the resumable suites of scripts/base-trial.sh
# (run_suites with RESUME_DIR) on stubs, on any machine (no docker, no rig).
# The function and its two patterns are taken from the script itself (awk
# ranges); jump-test.sh is a stand-in that writes a log with pytest's last line
# and notes that it ran.
#
# What it holds down (each a scenario): without RESUME_DIR every suite runs;
# with it a suite of the same side whose newest complete log lies in an earlier
# run's directory of the day is not run again and its log is taken (the newest
# complete one, not an older one), a suite a stop cut in half runs, a suite that
# had nothing to run runs, a complete log of the OTHER side is not taken, a run
# does not take its own log for an earlier one's, and a second start of a day
# takes what the first finished there and runs only the rest.
# usage: tests/base-trial-resume-test.sh [<path to scripts/base-trial.sh>]
# Exit status 0 when every scenario passes. About a second.
set -u
R=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
SRC=${1:-$R/scripts/base-trial.sh}
T=$(mktemp -d /tmp/btres.XXXXXX)
trap 'rm -rf "$T"' EXIT
fails=0
ok()  { echo "ok   $1"; }
bad() { echo "FAIL $1${2:+ :: $2}"; fails=$((fails + 1)); }

eval "$(awk '/^SUMMARY_RE=/' "$SRC")"
eval "$(awk '/^BROKEN_RE=/' "$SRC")"
eval "$(awk '/^run_suites\(\) \{/,/^\}/' "$SRC")"
declare -F run_suites > /dev/null && [ -n "${SUMMARY_RE:-}" ] && [ -n "${BROKEN_RE:-}" ] \
  || { echo "run_suites or its patterns were not extracted"; exit 2; }
say() { echo "$*"; }
SUITES=("parser|tests/parser|0" "core-cache|tests/core|0" "sched|tests/sched|0" "fork|tests/fork|1")

S=$T/bin
mkdir -p "$S"
cat > "$S/jump-test.sh" <<'EOF'
#!/bin/bash
echo "ran $(basename "$2")" >> "$(dirname "$0")/../jump-test.calls"
printf 'stuff\n7 passed in 1.00s (0:00:01)\n' > "$2"
EOF
chmod +x "$S/jump-test.sh"
NEW_IMAGE=img
CPUS=1
RUN=/nonexistent
day=$T/day
mkdir -p "$day/old1/suites" "$day/old2/suites"
printf 'stuff\n10 passed in 2.00s (0:00:02)\n' > "$day/old1/suites/stock-old1-parser.log"                   # complete
printf 'stuff\nKilled\n' > "$day/old1/suites/stock-old1-core-cache.log"                                  # a suite a stop cut in half
printf 'ERROR: file or directory not found: x\nno tests ran in 0.00s\n' > "$day/old1/suites/stock-old1-fork.log"   # nothing to run there
printf 'stuff\n5 passed, 1 failed in 3.00s (0:00:03)\n' > "$day/old1/suites/fork-old1-parser.log"       # complete, the other side
printf 'stuff\n4 passed in 1.00s\n' > "$day/old2/suites/stock-old2-parser.log"                           # complete, but older
touch -d '2020-01-01' "$day/old2/suites/stock-old2-parser.log"
ran() { sort -u "$T/jump-test.calls" | tr '\n' ' '; }
summary() { cut -c1-60 "$1"/suites/"$2"-summary.txt | tr '\n' '|'; }

# A without RESUME_DIR every suite runs
: > "$T/jump-test.calls"; J=$T/a
run_suites /tree stock-new > "$T/a.out" 2>&1
[ "$(ran)" = "ran stock-new-core-cache.log ran stock-new-fork.log ran stock-new-parser.log ran stock-new-sched.log " ] \
  && ok "A without RESUME_DIR every suite runs" || bad "A" "$(ran)"
# B with RESUME_DIR: the complete parser log of the stock side is taken, the newest complete one; the rest runs
: > "$T/jump-test.calls"; J=$T/b
RESUME_DIR=$day run_suites /tree stock-new > "$T/b.out" 2>&1
[ "$(ran)" = "ran stock-new-core-cache.log ran stock-new-fork.log ran stock-new-sched.log " ] \
  && [ "$(tail -n 1 "$J/suites/stock-new-parser.log")" = "10 passed in 2.00s (0:00:02)" ] \
  && grep -qF 'parser resumed :: 10 passed in 2.00s (0:00:02)' "$J/suites/stock-new-summary.txt" \
  && grep -qF 'core-cache rc=0 :: 7 passed in 1.00s (0:00:01)' "$J/suites/stock-new-summary.txt" \
  && ok "B with RESUME_DIR: parser is taken from the earlier run (the newest complete log), the cut suite and the one with nothing to run run again" \
  || bad "B" "ran: $(ran) | summary: $(summary "$J" stock-new)"
# C the other side: the fork side's parser is taken from its own earlier log, not from the stock side's
: > "$T/jump-test.calls"; J=$T/c
RESUME_DIR=$day run_suites /tree fork-new > "$T/c.out" 2>&1
[ "$(ran)" = "ran fork-new-core-cache.log ran fork-new-fork.log ran fork-new-sched.log " ] \
  && [ "$(tail -n 1 "$J/suites/fork-new-parser.log")" = "5 passed, 1 failed in 3.00s (0:00:03)" ] \
  && ok "C the fork side takes its own earlier log, never the stock side's" || bad "C" "ran: $(ran) | summary: $(summary "$J" fork-new)"
# D a run inside RESUME_DIR does not take its own log for an earlier one's: the
# same directory twice, with nothing earlier in the day
: > "$T/jump-test.calls"; d=$T/d; J=$d/cur
RESUME_DIR=$d run_suites /tree stock-cur > /dev/null 2>&1
RESUME_DIR=$d run_suites /tree stock-cur > /dev/null 2>&1
[ "$(sort "$T/jump-test.calls" | wc -l)" = 8 ] \
  && ok "D a run never takes its own log for an earlier one's: the same directory twice runs everything twice" || bad "D" "$(ran)"
# E a second start of a day takes what the first finished there and runs the rest
: > "$T/jump-test.calls"; d=$T/e; mkdir -p "$d/first/suites"
printf 'stuff\n9 passed in 9.00s (0:00:09)\n' > "$d/first/suites/stock-first-sched.log"
J=$d/second
RESUME_DIR=$d run_suites /tree stock-second > /dev/null 2>&1
[ "$(ran)" = "ran stock-second-core-cache.log ran stock-second-fork.log ran stock-second-parser.log " ] \
  && [ "$(tail -n 1 "$J/suites/stock-second-sched.log")" = "9 passed in 9.00s (0:00:09)" ] \
  && ok "E a second start of the day takes what the first finished and runs only the rest" || bad "E" "$(ran)"
echo "$fails failure(s)"
exit $(( fails > 0 ))
