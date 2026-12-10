#!/bin/bash
# trial-guard-mock-test.sh <trial-guard.sh> - the guard of a trial on a mock rig: the
# status file, health, the image and the driver are files and functions; the
# switch is a command that writes a marker. Every path the guard can take.
G=$(readlink -f "${1:?guard.sh}")   # absolute: the mock cds elsewhere
W=$(mktemp -d /tmp/guard-mock.XXXXXX)
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$W/$1/guard.log" 2>/dev/null; check $? "$1: the log has /$2/"; }
nothas() { /usr/bin/grep -qE "$2" "$W/$1/guard.log" 2>/dev/null && return 1; return 0; }
start() {  # $1 = scene, rest: env
  local s=$1; shift
  mkdir -p "$W/$s/jump-next"
  ( cd / && env D="$W/$s" J="$W/$s/jump-next" ST="$W/$s/jump-next/trial.status" ON="$W/$s/guard.on" GL="$W/$s/guard.log" MARK="$W/$s/restored" RUN=/ GUARD_POLL="${POLL:-1}" PROD_IMAGE=vllm-jump-test:f8d35134 "$@" bash "$G" ) &
  GPID=$!
}
status() {  # lines as base-trial.sh's say writes them: "<UTC stamp> <mark>"
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" > "$STF"
  [ $# -gt 1 ] && printf '%s %s\n' "$(date -u +%FT%TZ)" "$2" >> "$STF"
}
wait_guard() {  # until the guard has ended or $1 s are over
  local e=$(( $(date +%s) + ${1:-20} ))
  while [ $(date +%s) -lt $e ] && kill -0 "$GPID" 2>/dev/null; do sleep 0.5; done
  kill -0 "$GPID" 2>/dev/null && { kill "$GPID" 2>/dev/null; echo "  (the guard did not end in $1 s)"; return 1; }
  wait "$GPID" 2>/dev/null; return 0
}
POLL=1

echo "T1 the trial ended by itself, production back: leaves, no restore"
STF=$W/t1/jump-next/trial.status; sleep 1.1; start t1 GUARD_GRACE=6 HEALTHY_CMD=true IMG_CMD='echo vllm-jump-test:f8d35134'
sleep 1.2; status "trial x: deadline" "trial over in 59 min"; wait_guard 15
has t1 "the trial: trial over"; has t1 "production is back; the guard leaves"; check $([ -e $W/t1/restored ] && echo 1 || echo 0) "t1: no restore"

echo "T2 KEPT, production back inside the grace: leaves, no restore"
STF=$W/t2/jump-next/trial.status; sleep 1.1; start t2 GUARD_GRACE=8 HEALTHY_CMD=true IMG_CMD='[ -e /tmp/.gm-t2 ] && echo vllm-jump-test:f8d35134 || echo vllm-jump-test:a7969e71'
rm -f /tmp/.gm-t2; sleep 1.2; status "trial x" "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; ( sleep 3; touch /tmp/.gm-t2 ) & wait_guard 20
has t2 "the trial: KEPT"; has t2 "production is back; the guard leaves"; check $([ -e $W/t2/restored ] && echo 1 || echo 0) "t2: no restore"

echo "T3 KEPT, the grace runs out: restores"
STF=$W/t3/jump-next/trial.status; sleep 1.1; start t3 GUARD_GRACE=5 HEALTHY_CMD=true IMG_CMD='echo vllm-jump-test:a7969e71' RESTORE_CMD='echo restored >> '$W'/t3/switch.log'
sleep 1.2; status "trial x" "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; wait_guard 25
has t3 "the window of 5 s is over: restoring"; check $([ -e $W/t3/restored ] && echo 0 || echo 1) "t3: the marker"; check $([ "$(cat $W/t3/switch.log 2>/dev/null)" = restored ] && echo 0 || echo 1) "t3: the switch ran once"

echo "T4 the trial ended DOWN: restores after the end wait"
STF=$W/t4/jump-next/trial.status; sleep 1.1; start t4 GUARD_END_WAIT=4 HEALTHY_CMD=false IMG_CMD='echo vllm-jump-test:a7969e71' RESTORE_CMD='echo restored >> '$W'/t4/switch.log'
sleep 1.2; status "trial x" "DOWN: serving stack not healthy after two launches - needs a hand"; wait_guard 25
has t4 "the trial ended without production back: restoring"; check $([ "$(cat $W/t4/switch.log 2>/dev/null)" = restored ] && echo 0 || echo 1) "t4: the switch ran once"

echo "T5 the status file is the old trial's: nothing happens until told off"
STF=$W/t5/jump-next/trial.status; start t5 HEALTHY_CMD=true IMG_CMD='echo vllm-jump-test:f8d35134'
sleep 3; status "trial old: deadline" "trial over in 59 min"; touch -d '2020-01-01' "$STF"; sleep 4; rm -f $W/t5/guard.on; wait_guard 15
has t5 "guard off by hand"; nothas t5 "restoring" ; check $? "t5: no restore"; check $([ -e $W/t5/restored ] && echo 1 || echo 0) "t5: no marker"

echo "T6 nothing serves and the driver is gone (SIGKILL): restores on the third poll"
STF=$W/t6/jump-next/trial.status; sleep 1.1; start t6 HEALTHY_CMD=false DRIVER_CMD=false IMG_CMD='echo vllm-jump-test:a7969e71' RESTORE_CMD='echo restored >> '$W'/t6/switch.log'
status "trial old" "trial over in 59 min"; touch -d '2020-01-01' "$STF"; wait_guard 20
has t6 "nothing serves and the trial's driver is gone: restoring"

echo "T7 nothing serves but the driver is alive (the GPU tests, a boot): no restore"
STF=$W/t7/jump-next/trial.status; sleep 1.1; start t7 HEALTHY_CMD=false DRIVER_CMD=true IMG_CMD='echo none' RESTORE_CMD='echo restored >> '$W'/t7/switch.log'
sleep 1.2; status "trial x: deadline" "PHASE gpu"; sleep 6; rm -f $W/t7/guard.on; wait_guard 15
has t7 "guard off by hand"; check $([ -e $W/t7/restored ] && echo 1 || echo 0) "t7: no restore while the trial runs"

echo "T8 RESTORED written, health comes inside the end wait: leaves, no restore"
STF=$W/t8/jump-next/trial.status; sleep 1.1; start t8 GUARD_END_WAIT=10 HEALTHY_CMD='[ -e /tmp/.gm-t8 ]' IMG_CMD='echo vllm-jump-test:f8d35134'
rm -f /tmp/.gm-t8; sleep 1.2; status "trial x" "RESTORED 200"; ( sleep 3; touch /tmp/.gm-t8 ) & wait_guard 20
has t8 "the trial: RESTORED 200"; has t8 "production is back; the guard leaves"; check $([ -e $W/t8/restored ] && echo 1 || echo 0) "t8: no restore"

echo "T9 KEPT, the candidate's image serves: that is not production back"
STF=$W/t9/jump-next/trial.status; sleep 1.1; start t9 GUARD_GRACE=4 HEALTHY_CMD=true IMG_CMD='echo vllm-jump-test:a7969e71' RESTORE_CMD='echo restored >> '$W'/t9/switch.log'
sleep 1.2; status "trial x" "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; wait_guard 20
has t9 "the window of 4 s is over: restoring"

echo "T10 the trial is still running (PHASE new-arm), the driver alive: nothing"
STF=$W/t10/jump-next/trial.status; sleep 1.1; start t10 HEALTHY_CMD=true IMG_CMD='echo vllm-jump-test:a7969e71' RESTORE_CMD='echo restored >> '$W'/t10/switch.log'
sleep 1.2; status "trial x" "PHASE new-arm"; sleep 5; rm -f $W/t10/guard.on; wait_guard 15
has t10 "guard off by hand"; check $([ -e $W/t10/restored ] && echo 1 || echo 0) "t10: no restore"

rm -f /tmp/.gm-t2 /tmp/.gm-t8
echo "GUARD MOCK: $ok ok, $bad failed ($W)"
[ "$bad" = 0 ]
