#!/bin/bash
# trial-window-mock-test.sh <trial-window.sh> - the window on a mock: KEPT -> probes -> hold -> restore; ended -> no window; release ends the hold
W=$(readlink -f "${1:?window.sh}"); T=$(mktemp -d /tmp/window-mock.XXXXXX); ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
mk() { mkdir -p "$T/$1/jump-next/scripts/probes"; touch "$T/$1/trial-launch.out"; sleep 1.1; printf '%s %s\n' "$(date -u +%FT%TZ)" "$2" > "$T/$1/jump-next/trial.status"; cat > "$T/$1/jump-next/scripts/probes/retention-branch.sh" <<'P'
#!/bin/bash
echo "## probe ran on $*"; echo "    branch, diverges at 19008  cached 17280"
P
cp "$T/$1/jump-next/scripts/probes/retention-branch.sh" "$T/$1/jump-next/scripts/probes/hermes-probe.sh"; cp "$T/$1/jump-next/scripts/probes/retention-branch.sh" "$T/$1/jump-next/scripts/probes/interleave-probe.sh"; cp "$T/$1/jump-next/scripts/probes/retention-branch.sh" "$T/$1/jump-next/scripts/probes/hermes-raw.sh"; }
run() { local s=$1; shift; ( env D="$T/$s" J="$T/$s/jump-next" ST="$T/$s/jump-next/trial.status" NEWER="$T/$s/trial-launch.out" P="$T/$s/jump-next/scripts/probes" RUN=/ POLL=1 "$@" bash "$W" ) & WP=$!; }
waitw() { local e=$(( $(date +%s) + ${1:-30} )); while [ $(date +%s) -lt $e ] && kill -0 "$WP" 2>/dev/null; do sleep 0.5; done; kill -0 "$WP" 2>/dev/null && { kill "$WP"; return 1; }; wait "$WP" 2>/dev/null; }
has() { /usr/bin/grep -qE "$2" "$T/$1/window.log" 2>/dev/null; check $? "$1: the log has /$2/"; }

echo "W1 KEPT: probes, the hold, the restore"
mk w1 "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; run w1 WINDOW_HOLD=3 RESTORE_CMD='echo restored >> '$T'/w1/switch.log'; waitw 40
has w1 "the candidate is kept"; has w1 "probe retention rc=0"; has w1 "probe hermes rc=0"; has w1 "probe interleave rc=0"; has w1 "probe hermes-raw rc=0"; has w1 "restoring production"; check $([ "$(cat $T/w1/switch.log 2>/dev/null | wc -l)" = 1 ] && echo 0 || echo 1) "w1: the switch ran once"; check $([ -s $T/w1/window-retention.out ] && echo 0 || echo 1) "w1: the probe's output is kept"

echo "W2 the trial restored by itself: no window, no switch"
mk w2 "trial over in 59 min"; run w2 RESTORE_CMD='echo restored >> '$T'/w2/switch.log'; waitw 20
has w2 "no window"; check $([ -e $T/w2/switch.log ] && echo 1 || echo 0) "w2: no switch"

echo "W3 KEPT, a release file ends the hold at once"
mk w3 "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; run w3 WINDOW_HOLD=60 RESTORE_CMD='echo restored >> '$T'/w3/switch.log'
sleep 4; touch "$T/w3/window-release"; waitw 30
has w3 "restoring production"; check $([ -e $T/w3/switch.log ] && echo 0 || echo 1) "w3: the switch ran"

echo "W4 a failing probe does not stop the window"
mk w4 "KEPT candidate serving"; printf '#!/bin/bash\nexit 3\n' > "$T/w4/jump-next/scripts/probes/hermes-probe.sh"; run w4 WINDOW_HOLD=2 RESTORE_CMD='echo restored >> '$T'/w4/switch.log'; waitw 40
has w4 "probe hermes rc=3"; has w4 "probe interleave rc=0"; has w4 "restoring production"

echo "W5 the old status file (before the launch): no window"
mkdir -p w5 2>/dev/null; mk w5 "KEPT candidate serving"; touch -d '2020-01-01' "$T/w5/jump-next/trial.status"; run w5 WINDOW_HOLD=2 RESTORE_CMD='echo restored >> '$T'/w5/switch.log'
sleep 4; touch "$T/w5/jump-next/trial.status"; waitw 30
has w5 "the candidate is kept"
echo "WINDOW MOCK: $ok ok, $bad failed ($T)"; rm -rf "$T"; [ "$bad" = 0 ]
