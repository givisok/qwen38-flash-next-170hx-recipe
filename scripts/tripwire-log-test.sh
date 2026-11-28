#!/bin/bash
# Unit test of tripwire-log.sh on a synthetic serving log - no docker, no rig.
# Usage: scripts/tripwire-log-test.sh [path to tripwire-log.sh]
set -u
S=${1:-$(dirname "$0")/tripwire-log.sh}
W=$(mktemp -d /tmp/tripwire-test.XXXXXX) || exit 2
trap 'rm -rf "$W"' EXIT
export TRIPWIRE_NO_DOCKER=1 TRIPWIRE_NO_PLE=1 STATE=$W/state TRIPWIRE_LOG=$W/log
SRC=$W/src.log
fail=0

run() { LOGSRC=$SRC bash "$S" > "$W/out" 2> "$W/err"; echo "rc=$?"; }
last() { tail -n 1 "$TRIPWIRE_LOG"; }
check() {  # $1 = test name, $2 = expected substring of the last log line
  if last | grep -qF -- "$2"; then echo "ok   $1"
  else echo "FAIL $1"; echo "     want: $2"; echo "     got:  $(last)"; fail=$((fail + 1)); fi
}

printf 'INFO a\nINFO b\nCapturing graphs 0%%|   | 0/13\rCapturing graphs 100%%|##| 13/13\nINFO c\n' > "$SRC"
echo "test1 $(run)"; check "first run: whole log is the interval, all zero, OK" \
  "lines=4(+4) cow=0 promote=0 tb=0 err=0 | total: cow=0 promote=0 tb=0 err=0 | PLE=- | OK"

printf 'INFO d\nWARNING [partial-cow] stale producer record req=abc idx=3\nTraceback (most recent call last):\n  File "x.py", line 1\nERROR engine\n[hash-promote] unexpected metadata blk=1\n[partial-cow] producer slot vacated by spec relocation req=abc\n' >> "$SRC"
echo "test2 $(run)"; check "second run: only the appended lines are counted, ALERT" \
  "lines=11(+7) cow=2 promote=1 tb=1 err=1 | total: cow=2 promote=1 tb=1 err=1 | PLE=- | ALERT"
if [ -s "$W/log-alerts.log" ]; then echo "ok   the matching lines are captured for $W/log-alerts.log ($(wc -l < "$W/log-alerts.log") lines)"
else echo "FAIL matching lines not captured"; fail=$((fail + 1)); fi

echo "test3 $(run)"; check "third run: nothing appended -> +0 and OK again" \
  "lines=11(+0) cow=0 promote=0 tb=0 err=0 | total: cow=2 promote=1 tb=1 err=1 | PLE=- | OK"

printf 'INFO x\n' > "$SRC"
echo "test4 $(run)"; check "log replaced (container re-created): whole log again, realign" \
  "lines=1(+1) realign cow=0 promote=0 tb=0 err=0 | total: cow=0 promote=0 tb=0 err=0 | PLE=- | OK"

: > "$SRC"
echo "test5 $(run)"; check "log emptied after it had lines: zero, marked realign" \
  "lines=0(+0) realign cow=0 promote=0 tb=0 err=0 | total: cow=0 promote=0 tb=0 err=0 | PLE=- | OK"

printf 'INFO y no newline yet' > "$SRC"
echo "test6 $(run)"; check "a trailing line still being written is not counted yet" "lines=0(+0)"
printf ' - completed\nINFO z\n' >> "$SRC"
echo "test7 $(run)"; check "that line completed later: counted once, no realign" \
  "lines=2(+2) cow=0 promote=0 tb=0 err=0 | total: cow=0 promote=0 tb=0 err=0 | PLE=- | OK"

printf 'ERROR one\n' >> "$SRC"
echo "test8 $(run)"; check "an ERROR-only interval is an ALERT with the other counters at 0" \
  "lines=3(+1) cow=0 promote=0 tb=0 err=1 | total: cow=0 promote=0 tb=0 err=1 | PLE=- | ALERT"
echo "test9 $(run)"; check "next hour clean again: OK, totals keep the ERROR" \
  "lines=3(+0) cow=0 promote=0 tb=0 err=0 | total: cow=0 promote=0 tb=0 err=1 | PLE=- | OK"

# the docker code path, through a fake docker on PATH (the real CLI writes a
# missing-container error to stderr and exits 1 without any log lines)
mkdir -p "$W/bin"
cat > "$W/bin/docker" <<'EOF'
#!/bin/bash
[ "$1" = inspect ] && { echo "$FAKE_INFO"; exit 0; }
[ "$1" = logs ] || exit 0
if [ "${FAKE_LOG_RC:-0}" != 0 ]; then
  echo "Error response from daemon: No such container: qwen-intel" >&2; exit "$FAKE_LOG_RC"
fi
cat "$FAKE_LOG"; echo "WARNING [partial-cow] on the container's stderr" >&2; exit 0
EOF
chmod +x "$W/bin/docker"
run_docker() {  # $1 = FAKE_LOG_RC
  env -u TRIPWIRE_NO_DOCKER PATH="$W/bin:$PATH" FAKE_LOG="$SRC" FAKE_LOG_RC="$1" \
      FAKE_INFO="$(date -u -d '-90030 seconds' +%Y-%m-%dT%H:%M:%SZ) 2 running" bash "$S" > "$W/out" 2> "$W/err"
  echo "rc=$?"
}
echo "test10 $(run_docker 1)"; check "docker cannot give the log: NOLOG with docker's message, not a verdict" \
  "| NOLOG (Error response from daemon: No such container: qwen-intel)"
printf 'INFO via docker\n' > "$SRC"
echo "test11 $(run_docker 0)"; check "real docker path: the container's stderr is part of the log (the tripwire lives there)" \
  "up=1d01h00m restarts=2 lines=2(+2) cow=1 promote=0 tb=0 err=0 | total: cow=1 promote=0 tb=0 err=0 | PLE=- | ALERT"

echo "state after the last run: $(cut -c1-50 "$W/state")"
echo "stdout of a run = its log line: $(cat "$W/out" | cut -c1-40)..."
echo
if [ "$fail" -eq 0 ]; then echo "ALL OK"; else echo "$fail FAILED"; fi
exit "$fail"
