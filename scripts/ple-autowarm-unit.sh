#!/bin/bash
# Unit test of ple-autowarm.sh's --watch loop, offline: fake docker, curl and
# python3 stand in for the container, the server and ple_resident.py. No rig,
# no page cache, nothing deployed.
#
#   scripts/ple-autowarm-unit.sh [path/to/ple-autowarm.sh]
#
# Scenario: instance A comes up and is warmed; while that warm is still
# running, the container is replaced by instance B (a switch). B must be
# warmed as well once it answers. Prints PASS or FAIL per assertion and
# exits non-zero on a failure. The version before 2026-11-29 marked B as
# seen without warming it.
set -u
SRC=${1:-$(dirname "$0")/ple-autowarm.sh}
W=$(mktemp -d)
ST=$W/state
BIN=$W/bin
RUN=$W/run
mkdir -p "$ST" "$BIN" "$RUN/tools" "$RUN/configs" "$RUN/runs"
echo 10 > "$ST/pct"
echo "aaaa1111" > "$ST/inst"
echo "2026-11-29T10:00:00Z" > "$ST/started"
rm -f "$ST/healthy"
printf 'api-key: test-key-not-real\n' > "$RUN/configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml"

# the fakes: the sandbox state is their only source of truth
cat > "$BIN/docker" <<'FAKE'
#!/bin/bash
[ "$1" = inspect ] && echo "$(cat __ST__/inst) $(cat __ST__/started)"
FAKE
cat > "$BIN/curl" <<'FAKE'
#!/bin/bash
[ -f __ST__/healthy ] && echo 200 || echo 000
FAKE
cat > "$BIN/python3" <<'FAKE'
#!/bin/bash
# ple_resident.py: the residency comes from the sandbox state; --warm takes
# WARM_S seconds and lands at 100 % - unless the container was replaced
# meanwhile, as on the rig: the new container's weight load ends after the
# warm and evicts the table again.
case " $* " in
  *" --warm "*)
    inst0=$(cat __ST__/inst)
    sleep "${WARM_S:-4}"
    if [ "$(cat __ST__/inst)" = "$inst0" ]; then echo 100 > __ST__/pct; else echo 10 > __ST__/pct; fi
    echo "warm: read the table" ;;
  *ple_resident.py*)
    echo "PLE files=33 resident=4.7/47.68GiB ($(cat __ST__/pct).0%) least=x 1% | OTHER shards files=56 resident=0.00GiB of 85.2" ;;
  *) exec /usr/bin/python3 "$@" ;;
esac
FAKE
for f in docker curl python3; do sed -i "s|__ST__|$ST|g" "$BIN/$f"; chmod +x "$BIN/$f"; done

fails=0
check() {  # $1 = description, $2 = exit status of the condition (0 = ok)
  if [ "$2" = 0 ]; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi
}
LOGF=$RUN/runs/ple-autowarm.log

PATH="$BIN:$PATH" PLE_AUTOWARM_RUN="$RUN" PLE_AUTOWARM_POLL_S=1 PLE_AUTOWARM_LOOP_S=2 \
  WARM_S=5 setsid nohup bash "$SRC" --watch > "$W/watch.out" 2>&1 < /dev/null &
sleep 3
touch "$ST/healthy"                                    # A answers
sleep 7                                                # three polls, then A's warm starts (5 s)
echo "A's warm started by now: $(grep -c 'warm (new server instance aaaa1111' "$LOGF")"
echo "bbbb2222" > "$ST/inst"                           # B replaces A while A is being warmed
echo "2026-11-29T10:05:00Z" > "$ST/started"
sleep 17                                               # A's warm ends (table left cold); the loop must take B and warm it
echo "B's warm seen by now:   $(grep -c 'warm (new server instance bbbb2222' "$LOGF")"
pkill -f "bash $SRC --watch" 2>/dev/null
sleep 1
echo "--- watcher log ---"
cat "$LOGF"
check "instance A is warmed once it answers" \
  "$(grep -q 'warm (new server instance aaaa1111' "$LOGF"; echo $?)"
check "instance B, started while A was being warmed, is warmed too" \
  "$(grep -q 'warm (new server instance bbbb2222' "$LOGF"; echo $?)"
check "the table is back at 100 % (B's own warm ran, not only A's)" \
  "$( [ "$(cat "$ST/pct")" = 100 ]; echo $?)"
rm -rf "$W"
echo "$fails failure(s)"
exit "$fails"
