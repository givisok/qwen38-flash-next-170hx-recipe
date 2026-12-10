#!/bin/bash
# t_switch-to.sh - switch-to.sh on a mock rig: every path that stops, removes
# or launches a container is run here, where the container is four files.
# Nothing reaches docker, the rig or the network: RUN= and QWEN38FN_ENV=
# point the script at a fixture, and docker, curl, iptables, systemctl and
# sleep are stubs first on the PATH. The stubs keep their memory in a state
# directory, a new one per test; a test writes a knob there before it runs.
# SWITCH_SCRIPT=<file> tests another copy (the one before the hardening, to
# see what changed). 19 tests, under a minute. Written for the hardening of
# 2026-12-10.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT=${SWITCH_SCRIPT:-$HERE/../scripts/switch-to.sh}
FX=$(mktemp -d /tmp/t-switch.XXXXXX)
trap 'rm -rf "$FX"' EXIT
PASS=0; FAIL=0
N=0
newid() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }

# ---- the fixture -------------------------------------------------------
mkdir -p "$FX/run/tools" "$FX/run/runs/nd" "$FX/bin" "$FX/state0"
MOCK_STATE=$FX/state0
echo 'export QWEN38FN_API_KEY=mock' > "$FX/env"
printf '#!/bin/bash\necho "PLE resident=47.68/47.68GiB (100.0%%)"\n' > "$FX/run/tools/ple-autowarm.sh"
git init -q -b main "$FX/run/tree"
( cd "$FX/run/tree" && mkdir vllm && echo a > vllm/a.py && git add -A \
  && git -c user.name=t -c user.email=t@t commit -qm base && git rev-parse --short=10 HEAD > "$FX/base" \
  && echo b > vllm/a.py && git add -A && git -c user.name=t -c user.email=t@t commit -qm head )
for tag in go back; do
  cat > "$FX/run/runs/nd/$tag.sh" <<EOF
#!/bin/bash
BASE=\${BASE:-$(cat "$FX/base")}
IMAGE=\${IMAGE:-vllm-jump-test:$tag}
FORK=\${FORK:-$FX/run/tree}
echo "overlay: 1 files"
docker rm -f qwen-intel 2>/dev/null || true
exec docker run -d --name qwen-intel "\$IMAGE"
EOF
done

cat > "$FX/bin/docker" <<'EOF'
#!/bin/bash
# the stub: a container is id, image, status and serving under $MOCK_STATE;
# what it did lands in events, one line per call
S=$MOCK_STATE
ev() { echo "$1" >> "$S/events"; }
newid() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
have() { [ -s "$S/id" ]; }
err() { echo "Error: No such object: qwen-intel" >&2; exit 1; }
case "$1" in
  image) exit 0 ;;
  inspect)
    have || err
    o=$3
    o=${o//'{{.Id}}'/$(cat "$S/id")}
    o=${o//'{{.State.Status}}'/$(cat "$S/status")}
    o=${o//'{{.Config.Image}}'/$(cat "$S/image")}
    o=${o//'{{.State.StartedAt}}'/2026-12-10T05:03:26Z}
    o=${o//'{{.RestartCount}}'/0}
    o=${o//'{{.HostConfig.RestartPolicy.Name}}'/unless-stopped}
    o=${o//'{{len .HostConfig.Binds}}'/7}
    echo "$o" ;;
  logs) have || err; cat "$S/log" ;;
  stop)
    ev stop
    [ -e "$S/term_during_stop" ] && kill -TERM "$PPID"
    if have; then echo exited > "$S/status"; echo 0 > "$S/serving"; fi ;;
  rm)
    have && ev "rm:$(cat "$S/id")"
    rm -f "$S/id" "$S/image" "$S/status"; echo 0 > "$S/serving" ;;
  start) ev start; echo running > "$S/status"; echo 1 > "$S/serving" ;;
  run)
    tag=${!#}; tag=${tag##*:}; ev "run:$tag"
    n=$(cat "$S/fail_runs" 2>/dev/null || echo 0)
    if [ "$n" -gt 0 ]; then
      echo $((n - 1)) > "$S/fail_runs"
      echo "docker: Error response from daemon: Unable to enable DNAT rule: No chain/target/match by that name" >&2
      if [ -e "$S/leave_created" ]; then newid > "$S/id"; echo "vllm-jump-test:$tag" > "$S/image"; echo created > "$S/status"; fi
      exit 125
    fi
    newid > "$S/id"; echo "vllm-jump-test:$tag" > "$S/image"
    echo running > "$S/status"
    if [ -e "$S/${tag}_serves" ]; then cat "$S/${tag}_serves" > "$S/serving"; else echo 1 > "$S/serving"; fi
    [ -e "$S/${tag}_exit" ] && { echo exited > "$S/status"; echo 0 > "$S/serving"; }
    if [ -s "$S/flip_after" ]; then ( /bin/sleep "$(cat "$S/flip_after")"; echo 1 > "$S/serving" ) & fi
    if [ -s "$S/foreign_after" ]; then
      ( if [ -e "$S/foreign_booting" ]; then boot=1; else boot=0; fi
        /bin/sleep "$(cat "$S/foreign_after")"; printf 'f%.0s' $(seq 64) > "$S/id"
        echo other:stack > "$S/image"; echo running > "$S/status"
        [ "$boot" = 1 ] && echo 0 > "$S/serving" || echo 1 > "$S/serving"
        touch "$S/foreign_ready"
        [ "$boot" = 1 ] && { /bin/sleep 1; echo 1 > "$S/serving"; } ) &
    fi
    head -c 16 /dev/urandom ;;
  *) echo "stub docker: unknown command $*" >&2; exit 2 ;;
esac
EOF
cat > "$FX/bin/curl" <<'EOF'
#!/bin/bash
[ "$(cat "$MOCK_STATE/serving" 2>/dev/null)" = 1 ] && echo 200 || echo 000
EOF
printf '#!/bin/bash\nexit 0\n' > "$FX/bin/sleep"
cat > "$FX/bin/iptables" <<'EOF'
#!/bin/bash
[ "${4:-}" = DOCKER ] && [ -e "$MOCK_STATE/nat_missing" ] && exit 1
echo "-N DOCKER"
EOF
cat > "$FX/bin/systemctl" <<'EOF'
#!/bin/bash
[ "${1:-}" = list-jobs ] && [ -e "$MOCK_STATE/shutdown" ] && echo "1 reboot.target start waiting"
exit 0
EOF
chmod +x "$FX/bin/"*

# ---- the helpers -------------------------------------------------------
scene() {  # a serving production container, nothing else; its own state directory
  N=$((N + 1)); rm -rf "$MOCK_STATE"; MOCK_STATE="$FX/state.$N"; mkdir -p "$MOCK_STATE"
  export MOCK_STATE
  newid > "$MOCK_STATE/id"; PROD=$(cat "$MOCK_STATE/id")
  echo vllm-jump-test:prod > "$MOCK_STATE/image"; echo running > "$MOCK_STATE/status"; echo 1 > "$MOCK_STATE/serving"
  printf 'Application startup complete\nGPU KV cache size: 8,522,153 tokens\n' > "$MOCK_STATE/log"
  : > "$MOCK_STATE/events"
  rm -rf "$FX/run/runs/jump-next"
}
start() {  # the switch in the background; $PID is its bash
  ( cd "$FX" && exec env RUN="$FX/run" QWEN38FN_ENV="$FX/env" MOCK_STATE="$MOCK_STATE" PATH="$FX/bin:$PATH" \
      BOOT_TIMEOUT="${BOOT_TIMEOUT:-3}" "$@" bash "$SCRIPT" runs/nd/go.sh runs/nd/back.sh ) > "${OUT:-$FX/switch.out}" 2>&1 &
  PID=$!
}
run() { start "$@"; wait "$PID"; RC=$?; }
st() { ls -t "$FX"/run/runs/jump-next/switch-*.status 2>/dev/null | head -n 1; }
verdict() { tail -n 1 "$(st)" | cut -d' ' -f2- | sed -E 's/ [0-9]+ s$//'; }
has() { /usr/bin/grep -qF -- "$*" "$(st)"; }          # a line of the status file
cur() { echo "$(cat "$MOCK_STATE/image" 2>/dev/null)/$(cat "$MOCK_STATE/status" 2>/dev/null)/$(cat "$MOCK_STATE/serving" 2>/dev/null)"; }
evs() { tr '\n' ' ' < "$MOCK_STATE/events"; }
until_ev() {  # $1 = an events line, at most five seconds
  local n=0
  until /usr/bin/grep -qxF -- "$1" "$MOCK_STATE/events" 2>/dev/null || [ "$n" -ge 250 ]; do /bin/sleep 0.02; n=$((n + 1)); done
}
until_file() {  # $1 = a path, at most five seconds
  local n=0
  until [ -e "$1" ] || [ "$n" -ge 250 ]; do /bin/sleep 0.02; n=$((n + 1)); done
}
check() {  # $1 = what, $2 = expected, $3 = got
  if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  ok    $1"
  else FAIL=$((FAIL + 1)); echo "  FAIL  $1: expected [$2], got [$3]"; fi
}
match() {  # $1 = what, $2 = an anchored regex, $3 = got
  if [[ "$3" =~ $2 ]]; then PASS=$((PASS + 1)); echo "  ok    $1"
  else FAIL=$((FAIL + 1)); echo "  FAIL  $1: [$3] does not match /$2/"; fi
}
lock_free() { ( exec 8>"$FX/run/runs/jump-next/switch.lock"; flock -n 8 ); }
t() { echo "== $*"; }

# ---- the tests ---------------------------------------------------------
t "1 the switch: stop, launch, 200, SWITCHED (exit 0)"
scene; run
check "exit" 0 "$RC"; check "verdict" "SWITCHED to runs/nd/go.sh in" "$(verdict)"
check "the container" "vllm-jump-test:go/running/1" "$(cur)"
match "what it did" "^stop rm:$PROD run:go \$" "$(evs)"
check "the lock is free after it" 0 "$(lock_free; echo $?)"

t "2 GO never serves: the fallback, exit 1"
scene; echo 0 > "$MOCK_STATE/go_serves"; BOOT_TIMEOUT=2 run
check "exit" 1 "$RC"; check "verdict" "FELL BACK to runs/nd/back.sh in" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"
match "what it did" "^stop rm:$PROD run:go rm:[0-9a-f]{64} run:back \$" "$(evs)"

t "3 GO's container stops running: the fallback"
scene; touch "$MOCK_STATE/go_exit"; BOOT_TIMEOUT=2 run
check "exit" 1 "$RC"; check "verdict" "FELL BACK to runs/nd/back.sh in" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"

t "4 neither serves: DOWN, exit 1"
scene; echo 0 > "$MOCK_STATE/go_serves"; echo 0 > "$MOCK_STATE/back_serves"; BOOT_TIMEOUT=2 run
check "exit" 1 "$RC"; check "last line" "DOWN: neither stack serves - needs a hand" "$(verdict)"
check "the container" "vllm-jump-test:back/running/0" "$(cur)"

t "5 the lock is held: refused before it writes a word (exit 3)"
scene; mkdir -p "$FX/run/runs/jump-next"; exec 8> "$FX/run/runs/jump-next/switch.lock"; flock -n 8
run; exec 8>&-
check "exit" 3 "$RC"; check "said why" 1 "$(/usr/bin/grep -c 'another switch runs' "$FX/switch.out")"
check "no status file" 0 "$(ls "$FX"/run/runs/jump-next/switch-*.status 2>/dev/null | wc -l)"
check "nothing touched" "" "$(evs)"

t "6 no DOCKER chain in the nat table: ABORT while the serving container still serves"
scene; touch "$MOCK_STATE/nat_missing"; run
check "exit" 1 "$RC"; check "said why" 1 "$(has 'ABORT: docker cannot publish a port' && echo 1 || echo 0)"
check "nothing touched" "" "$(evs)"; check "the container" "vllm-jump-test:prod/running/1" "$(cur)"

t "7 PREFLIGHT_ONLY=1: the checks, then nothing (exit 0)"
scene; run PREFLIGHT_ONLY=1
check "exit" 0 "$RC"; check "last line" "PREFLIGHT ONLY: nothing stopped" "$(verdict)"
check "nothing touched" "" "$(evs)"

t "8 TERM during GO's boot: the trap puts the fallback back (exit 143)"
scene; echo 0 > "$MOCK_STATE/go_serves"; echo 2 > "$MOCK_STATE/flip_after"
start; until_ev "run:go"; kill -TERM "$PID"; wait "$PID"; RC=$?
check "exit" 143 "$RC"; check "said why" 1 "$(has 'exit with the rig down: putting runs/nd/back.sh back' && echo 1 || echo 0)"
check "verdict" "FELL BACK to runs/nd/back.sh" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"
match "what it did" "^stop rm:$PROD run:go rm:[0-9a-f]{64} run:back \$" "$(evs)"
check "the lock is free after it" 0 "$(lock_free; echo $?)"

t "9 TERM during GO's boot while the system shuts down: nothing removed, nothing launched"
scene; touch "$MOCK_STATE/shutdown"; echo 0 > "$MOCK_STATE/go_serves"; echo 2 > "$MOCK_STATE/flip_after"
start; until_ev "run:go"; GO=$(cat "$MOCK_STATE/id"); kill -TERM "$PID"; wait "$PID"; RC=$?
check "exit" 143 "$RC"
check "last line" 1 "$(has 'SIGNALED (TERM) while the system shuts down: nothing removed, nothing launched - the container as it is comes back after the boot; it is the one this switch launched - switch to production if that is not it' && echo 1 || echo 0)"
check "GO's container is the one that stays" "vllm-jump-test:go/$GO" "$(cat "$MOCK_STATE/image")/$(cat "$MOCK_STATE/id")"
match "what it did" "^stop rm:$PROD run:go \$" "$(evs)"

t "10 another's container takes the name during GO's boot and is still booting, then TERM: left alone and waited for"
scene; echo 1 > "$MOCK_STATE/foreign_after"; touch "$MOCK_STATE/foreign_booting"; echo 0 > "$MOCK_STATE/go_serves"
start; until_file "$MOCK_STATE/foreign_ready"; kill -TERM "$PID"; wait "$PID"; RC=$?
check "exit" 143 "$RC"
check "said what it left" 1 "$(has 'neither served before this switch nor was launched by it: left as it is' && echo 1 || echo 0)"
check "verdict" "the container that holds the name serves: left as it is" "$(verdict)"
check "the container" "other:stack/$(printf 'f%.0s' $(seq 64))/1" "$(cat "$MOCK_STATE/image")/$(cat "$MOCK_STATE/id")/$(cat "$MOCK_STATE/serving")"
match "what it did" "^stop rm:$PROD run:go \$" "$(evs)"

t "10b another's container takes the name and serves before GO does: no SWITCHED, left alone, exit 1"
scene; echo 1 > "$MOCK_STATE/foreign_after"; echo 0 > "$MOCK_STATE/go_serves"
run
check "exit" 1 "$RC"; check "said what answered" 1 "$(has "another's container answers 200 (other:stack), not the one go launched" && echo 1 || echo 0)"
check "verdict" "the container that holds the name serves: left as it is" "$(verdict)"
check "the container" "other:stack/$(printf 'f%.0s' $(seq 64))/1" "$(cat "$MOCK_STATE/image")/$(cat "$MOCK_STATE/id")/$(cat "$MOCK_STATE/serving")"
match "what it did" "^stop rm:$PROD run:go \$" "$(evs)"

t "11 TERM while the serving container is being stopped: the trap puts the fallback back"
scene; touch "$MOCK_STATE/term_during_stop"; run
check "exit" 143 "$RC"; check "verdict" "FELL BACK to runs/nd/back.sh" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"
match "what it did" "^stop rm:$PROD run:back \$" "$(evs)"

t "12 the same during a system shutdown: the stopped container is started again, nothing else"
scene; touch "$MOCK_STATE/term_during_stop" "$MOCK_STATE/shutdown"; run
check "exit" 143 "$RC"
check "said why" 1 "$(has 'the container this switch had stopped is started again' && echo 1 || echo 0)"
check "last line" 1 "$(has 'SIGNALED (TERM) while the system shuts down' && echo 1 || echo 0)"
check "the container" "vllm-jump-test:prod/$PROD/1" "$(cat "$MOCK_STATE/image")/$(cat "$MOCK_STATE/id")/$(cat "$MOCK_STATE/serving")"
match "what it did" "^stop start \$" "$(evs)"

t "13 a launch that dies at the port (rc=125, one left in created): removed, the fallback"
scene; echo 1 > "$MOCK_STATE/fail_runs"; touch "$MOCK_STATE/leave_created"; run
check "exit" 1 "$RC"; check "said why" 1 "$(has 'go: launch rc=125' && echo 1 || echo 0)"
check "verdict" "FELL BACK to runs/nd/back.sh in" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"
match "what it did" "^stop rm:$PROD run:go rm:[0-9a-f]{64} run:back \$" "$(evs)"

t "14 the engine dies twice in its start-up: the fallback at once"
scene; printf 'Engine core initialization failed\nEngine core initialization failed\n' > "$MOCK_STATE/log"; echo 0 > "$MOCK_STATE/go_serves"; run
check "exit" 1 "$RC"; check "said why" 1 "$(/usr/bin/grep -cE 'the engine died in its start-up 2 times after' "$(st)")"
check "verdict" "FELL BACK to runs/nd/back.sh in" "$(verdict)"; check "the container" "vllm-jump-test:back/running/1" "$(cur)"

t "15 nothing serves when the switch starts and GO fails: the fallback brings the rig up"
scene; rm -f "$MOCK_STATE/id" "$MOCK_STATE/image" "$MOCK_STATE/status"; echo 0 > "$MOCK_STATE/go_serves"; BOOT_TIMEOUT=2 run
check "exit" 1 "$RC"; check "verdict" "FELL BACK to runs/nd/back.sh in" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"
match "what it did" "^stop run:go rm:[0-9a-f]{64} run:back \$" "$(evs)"

t "16 a second switch while the first is in its boot: refused, the first goes on"
scene; echo 0 > "$MOCK_STATE/go_serves"; echo 2 > "$MOCK_STATE/flip_after"
start; P1=$PID; until_ev "run:go"
OUT="$FX/switch2.out" run; RC2=$RC; wait "$P1"; RC1=$?
check "the second's exit" 3 "$RC2"; check "the second said why" 1 "$(/usr/bin/grep -c 'another switch runs' "$FX/switch2.out")"
check "the first's exit" 0 "$RC1"; check "the first's verdict" "SWITCHED to runs/nd/go.sh in" "$(verdict)"
check "one status file" 1 "$(ls "$FX"/run/runs/jump-next/switch-*.status | wc -l)"
match "what they did together" "^stop rm:$PROD run:go \$" "$(evs)"
check "the lock is free after both" 0 "$(lock_free; echo $?)"

t "17 HUP during GO's boot: the fallback by the trap"
scene; echo 0 > "$MOCK_STATE/go_serves"
start; until_ev "run:go"; kill -HUP "$PID"; wait "$PID"; RC=$?
check "exit" 143 "$RC"; check "verdict" "FELL BACK to runs/nd/back.sh" "$(verdict)"
check "the container" "vllm-jump-test:back/running/1" "$(cur)"
match "what it did" "^stop rm:$PROD run:go rm:[0-9a-f]{64} run:back \$" "$(evs)"

t "18 the lock is free after an abort and after a fallback"
scene; touch "$MOCK_STATE/nat_missing"; run; check "after the abort" 0 "$(lock_free; echo $?)"
scene; echo 0 > "$MOCK_STATE/go_serves"; BOOT_TIMEOUT=1 run; check "after the fallback" 0 "$(lock_free; echo $?)"

echo "T SWITCH: $((PASS + FAIL)) checks, $PASS ok, $FAIL failed ($SCRIPT)"
[ "$FAIL" = 0 ]
