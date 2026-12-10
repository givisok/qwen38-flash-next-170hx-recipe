#!/bin/bash
# trial-window-mock-test.sh <trial-window.sh> - the window on a mock: KEPT -> probes -> hold -> restore; ended -> no window; release ends the hold
# usage: bash tests/trial-window-mock-test.sh scripts/trial-window.sh   (one argument: the window; the
#        guard's mock is the other file and takes two). Exit status 0 when every check passes.
W=$(readlink -f "${1:?window.sh}"); T=$(mktemp -d /tmp/window-mock.XXXXXX); ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
mk() { mkdir -p "$T/$1/jump-next/scripts/probes"; touch "$T/$1/trial-launch.out"; sleep 1.1; printf '%s %s\n' "$(date -u +%FT%TZ)" "$2" > "$T/$1/jump-next/trial.status"; cat > "$T/$1/jump-next/scripts/probes/retention-branch.sh" <<'P'
#!/bin/bash
echo "## probe ran on $*"; echo "    branch, diverges at 19008  cached 17280"
P
cp "$T/$1/jump-next/scripts/probes/retention-branch.sh" "$T/$1/jump-next/scripts/probes/hermes-probe.sh"; cp "$T/$1/jump-next/scripts/probes/retention-branch.sh" "$T/$1/jump-next/scripts/probes/interleave-probe.sh"; cp "$T/$1/jump-next/scripts/probes/retention-branch.sh" "$T/$1/jump-next/scripts/probes/hermes-raw.sh"; }
run() { local s=$1; shift; ( env D="$T/$s" J="$T/$s/jump-next" ST="$T/$s/jump-next/trial.status" NEWER="$T/$s/trial-launch.out" P="$T/$s/jump-next/scripts/probes" RUN=/ POLL=1 PROD_REFS=0 "$@" bash "$W" ) & WP=$!; }   # PROD_REFS=0 unless a scenario says other
waitw() { local e=$(( $(date +%s) + ${1:-30} )); while [ $(date +%s) -lt $e ] && kill -0 "$WP" 2>/dev/null; do sleep 0.5; done; kill -0 "$WP" 2>/dev/null && { kill "$WP"; return 1; }; wait "$WP" 2>/dev/null; }
has() { /usr/bin/grep -qE "$2" "$T/$1/window.log" 2>/dev/null; check $? "$1: the log has /$2/"; }
lacks() { if /usr/bin/grep -qE "$2" "$T/$1/window.log" 2>/dev/null; then check 1 "$3"; else check 0 "$3"; fi; }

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
mk w5 "KEPT candidate serving"; touch -d '2020-01-01' "$T/w5/jump-next/trial.status"; run w5 WINDOW_HOLD=2 RESTORE_CMD='echo restored >> '$T'/w5/switch.log'
sleep 4; touch "$T/w5/jump-next/trial.status"; waitw 30
has w5 "the candidate is kept"
echo "W6 after the restore: the references on production, by PROD_REFS_CMD"
mk w6 "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; run w6 WINDOW_HOLD=2 RESTORE_CMD='echo restored >> '$T'/w6/switch.log' PROD_REFS=1 PROD_REFS_CMD='echo "refs: D=$D YML=$YML RUN=$RUN after-switch=$([ -e '$T'/w6/switch.log ] && echo yes || echo no)" > '$T'/w6/refs.log'; waitw 40
has w6 "the references on production"; check $([ -e $T/w6/refs.log ] && echo 0 || echo 1) "w6: the references command ran"; /usr/bin/grep -qE '^refs: D='$T'/w6 YML=/+configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml RUN=/ after-switch=yes$' "$T/w6/refs.log"; check $? "w6: after the switch, with the directory and production's yml"

echo "W7 a references command that fails: said, the window goes on"
mk w7 "KEPT candidate serving (KEEP_NEW=1); rollback = ./x"; run w7 WINDOW_HOLD=2 RESTORE_CMD='echo restored >> '$T'/w7/switch.log' PROD_REFS=1 PROD_REFS_CMD='exit 7'; waitw 40
has w7 "the references: rc=7"; check $([ "$(cat $T/w7/switch.log 2>/dev/null | wc -l)" = 1 ] && echo 0 || echo 1) "w7: the switch ran once all the same"

echo "W8 PROD_REFS=0: no references command"
lacks w1 "the references on production" "w1 ran with PROD_REFS=0: no line of the references in its log"

echo "W9 without PROD_REFS_CMD the command is prod-refs.sh next to the window, and its refusal is said"
mk w9 "KEPT candidate serving"; run w9 WINDOW_HOLD=2 RESTORE_CMD='echo restored >> '$T'/w9/switch.log' PROD_REFS=1; waitw 40
has w9 "the references: rc=1" "w9: prod-refs.sh refused (no rig here) and the window says so"

echo "WINDOW MOCK: $ok ok, $bad failed ($T)"; [ "$KEEP" = 1 ] || rm -rf "$T"; [ "$bad" = 0 ]
