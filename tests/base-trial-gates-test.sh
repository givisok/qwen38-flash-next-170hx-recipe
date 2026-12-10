#!/bin/bash
# base-trial-gates-test.sh - the two gates (phase 0) and the dead-engine rule
# of scripts/base-trial.sh on stubs, on any machine (no docker, no rig, no
# network). The functions are taken from the script itself (awk ranges);
# `docker` and `sleep` are stubs first on the PATH.
#
# What it holds down, the gates: both run in order on the candidate's image,
# tree and yml, the tree mounted as the launcher mounts it, the config check
# in 4g and the model check in 6g; only the serving container's VLLM_*
# variables (short ones) go into the env file, which is removed afterwards; a
# failed config gate (status 3: the layer-type gate) fails the phase while the
# model gate still runs; a gate script missing next to base-trial.sh fails the
# phase before any container; SKIP_GATES=1 runs nothing; GATES_ONLY=1 ends
# after the gates.
# The dead-engine rule: a boot whose engine died twice in its start-up ends
# the wait with 2 long before the timeout; without the second argument (the
# restore's wait) the same log is waited out to 1; a container that is not
# running ends it a minute later; a 200 ends it at once.
# usage: tests/base-trial-gates-test.sh [<path to scripts/base-trial.sh>]
# Exit status 0 when every scenario passes. About two seconds.
set -u
R=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
SRC=${1:-$R/scripts/base-trial.sh}
T=$(mktemp -d /tmp/btgates.XXXXXX)
trap 'rm -rf "$T"' EXIT
fails=0; checks=0
ok()  { checks=$((checks + 1)); echo "ok   $1"; }
bad() { checks=$((checks + 1)); fails=$((fails + 1)); echo "FAIL $1${2:+ :: $2}"; }
check() { if [ "$1" = 0 ]; then ok "$2"; else bad "$2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }

for f in gate run_gates phase_gates deaths wait_healthy; do
  eval "$(awk "/^$f\(\) \{/,/^\}/" "$SRC")"
done
eval "$(awk '/^DEAD_LINE=/' "$SRC")"
declare -F gate > /dev/null && declare -F wait_healthy > /dev/null && [ -n "${DEAD_LINE:-}" ] \
  || { echo "the functions were not extracted from $SRC"; exit 2; }

# ---- the stand-ins
W=$T/stubs
mkdir -p "$W" "$T/self" "$T/jump-next" "$T/fork" "$T/yml.d"
printf '#!/bin/bash\necho stub sleep "$*"\n' > "$W/sleep"
cat > "$W/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$STUB_DIR/docker.calls"
case "$1" in
  inspect)
    case "$3" in
      '{{range .Config.Env}}{{println .}}{{end}}')
        printf 'PATH=/usr/bin\nVLLM_FOO=1\nVLLM_ENABLE_CUDA=1\nOTHER=1\nVLLM_LONG=%s\n' "$(head -c 130 /dev/zero | tr '\0' a)" ;;
      '{{.State.Status}}') echo "${STATE:-running}" ;;
      *) echo "unexpected inspect: $3" >> "$STUB_DIR/docker.errors"; exit 9 ;;
    esac ;;
  logs)
    n=$(cat "$STUB_DIR/deaths" 2>/dev/null || echo 0)
    [ -n "${GROW:-}" ] && { n=$((n + 1)); echo "$n" > "$STUB_DIR/deaths"; }
    n=${n:-0}
    for i in $(seq 1 "$n"); do
      echo "(MainProcess pid=1) ERROR stuff"
      echo "RuntimeError: Engine core initialization failed. See root cause above."
    done ;;
  run)
    name=model
    for a in "$@"; do
      case "$a" in
        *jump-config-check.py:*) name=config ;;
        *.env) cp "$a" "$STUB_DIR/env.captured" ;;
      esac
    done
    eval "rc=\${RC_$(echo "$name" | tr a-z A-Z):-0}"
    if [ "$name" = config ]; then
      echo "layer types      pass: linear_attention x36, indexed_attention x12"
      [ "$rc" = 0 ] || echo "LAYER-TYPE GATE FAILED: the stand-in's refusal"
    else
      echo "TARGET MODEL BUILT in 1 s: StandIn"
      echo "DRAFT MODEL BUILT in 0 s: StandInDraft"
    fi
    exit "$rc" ;;
  *) echo "unexpected: $*" >> "$STUB_DIR/docker.errors"; exit 9 ;;
esac
EOF
chmod +x "$W/docker" "$W/sleep"
PATH="$W:$PATH"
touch "$T/self/jump-config-check.py" "$T/self/jump-modelcheck.py"
STUB_DIR=$T
export STUB_DIR RC_CONFIG RC_MODEL GROW STATE
J=$T/jump-next
STAMP=stamp
SELF=$T/self
NEW_IMAGE=img:candidate
NEW_FORK=$T/fork
YML=$T/yml.d/stack.yml
SELF_GPU=1
LOGSAY=$T/say.log
: > "$LOGSAY"
say() { echo "$*" >> "$LOGSAY"; }
mark() { echo "$*" >> "$T/marks"; }
health() { echo 200; }
code() { echo "${CODE:-000}"; }
calls() { /usr/bin/grep -c '^docker run' "$T/docker.calls"; }
reset() { : > "$T/docker.calls"; : > "$T/marks"; : > "$LOGSAY"; GROW= STATE=
  rm -f "$T/env.captured" "$T/deaths" "$T/docker.errors"; }

# ---- G1 both gates hold
reset; RC_CONFIG=0 RC_MODEL=0
run_gates > "$T/g1.out" 2>&1; rc=$?
check $rc "G1 both gates hold: run_gates returns 0 (rc=$rc)"
check $([ "$(calls)" = 2 ] && echo 0 || echo 1) "G1 two containers, one per gate ($(calls))"
check $([ "$(/usr/bin/grep '^docker run' "$T/docker.calls" | head -n 1 | /usr/bin/grep -c 'jump-config-check.py')" = 1 ] && \
        [ "$(/usr/bin/grep '^docker run' "$T/docker.calls" | tail -n 1 | /usr/bin/grep -c 'jump-modelcheck.py')" = 1 ] && echo 0 || echo 1) "G1 the config check first, then the model check"
check $([ -s "$T/docker.errors" ] && echo 1 || echo 0) "G1 docker was asked nothing else${T/docker.errors:+ ($(cat "$T/docker.errors"))}"
first=$(/usr/bin/grep '^docker run' "$T/docker.calls" | head -n 1)
has "$T/docker.calls" '^docker run --rm --gpus device=1 --network none --memory 4g --cpus 8 --env-file '"$J/trial-gates-$STAMP.env"' ' "G1 the config check: GPU 1, no network, 4g, the env file"
has "$T/docker.calls" ' --memory 6g ' "G1 the model check: 6g"
has "$T/docker.calls" "^docker run .*-v $NEW_FORK:/src:ro -v /home/models:/models:ro -v $YML:/extra/stack.yml:ro -v $SELF/jump-config-check.py:/extra/jump-config-check.py:ro " "G1 the mounts: the candidate's tree, the models, the very yml, the gate's script"
has "$T/docker.calls" ' --entrypoint bash '"$NEW_IMAGE"' -c ' "G1 the candidate's image"
check $([ ! -e "$J/trial-gates-$STAMP.env" ] && echo 0 || echo 1) "G1 the env file is removed afterwards"
check $([ "$(sort "$T/env.captured" | tr '\n' ' ')" = "VLLM_FOO=1 " ] && echo 0 || echo 1) "G1 only the serving container's short VLLM_ variables went in ($(tr '\n' ' ' < "$T/env.captured"))"
has "$LOGSAY" '^gates: config rc=0, model rc=0$' "G1 the line of the two results"
has "$LOGSAY" 'gate config rc=0 :: layer types' "G1 the config gate's line shows the gate's own words"
has "$LOGSAY" 'gate model rc=0 :: TARGET MODEL BUILT' "G1 the model gate's line shows what was built"

# ---- G2 the config gate refuses (status 3): the phase fails, the model gate still runs
reset; RC_CONFIG=3 RC_MODEL=0
run_gates > "$T/g2.out" 2>&1; rc=$?
check $([ "$rc" = 1 ] && [ "$(calls)" = 2 ] && echo 0 || echo 1) "G2 a refused config gate fails the phase, and the model gate still runs (rc=$rc, $(calls) containers)"
has "$LOGSAY" '^gates: config rc=3, model rc=0$' "G2 both results are in the line"
has "$LOGSAY" 'LAYER-TYPE GATE FAILED' "G2 the refusal's words are in the log line"

# ---- G3 the model gate refuses
reset; RC_CONFIG=0 RC_MODEL=1
run_gates > "$T/g3.out" 2>&1; rc=$?
check $([ "$rc" = 1 ] && [ "$(calls)" = 2 ] && echo 0 || echo 1) "G3 a failed model gate fails the phase (rc=$rc)"

# ---- G4 a gate's script is missing next to base-trial.sh
reset; mv "$SELF/jump-modelcheck.py" "$T/away.py"
run_gates > "$T/g4.out" 2>&1; rc=$?
mv "$T/away.py" "$SELF/jump-modelcheck.py"
check $([ "$rc" = 1 ] && [ "$(calls)" = 0 ] && echo 0 || echo 1) "G4 a missing gate script fails the phase before any container (rc=$rc, $(calls) containers)"

# ---- G5 the phase in the run: both hold
reset; SKIP_GATES=0 GATES_ONLY=0 RC_CONFIG=0 RC_MODEL=0
phase_gates > "$T/g5.out" 2>&1; rc=$?
check $([ "$rc" = 0 ] && /usr/bin/grep -qx 'GATES ok' "$T/marks" && [ "$(calls)" = 2 ] && echo 0 || echo 1) "G5 the phase marks GATES ok and goes on"

# ---- G6 SKIP_GATES=1
reset; SKIP_GATES=1 GATES_ONLY=0
phase_gates > "$T/g6.out" 2>&1; rc=$?
check $([ "$rc" = 0 ] && [ "$(calls)" = 0 ] && [ ! -s "$T/marks" ] && echo 0 || echo 1) "G6 SKIP_GATES=1: no container, no mark, the run goes on"
has "$LOGSAY" '^phase 0 skipped \(SKIP_GATES=1\)$' "G6 the narrative says so"

# ---- G7 GATES_ONLY=1 ends the run after the gates
reset; SKIP_GATES=0 GATES_ONLY=1 RC_CONFIG=0 RC_MODEL=0
( phase_gates > "$T/g7.out" 2>&1; echo "after=$?" >> "$T/g7.out" ) ; rc=$?
check $([ "$(calls)" = 2 ] && /usr/bin/grep -qx 'GATES ok' "$T/marks" && /usr/bin/grep -qx 'GATES_ONLY done' "$T/marks" && \
        ! /usr/bin/grep -q '^after=' "$T/g7.out" && echo 0 || echo 1) "G7 GATES_ONLY=1: the gates, two marks, and the run ends there"
has "$LOGSAY" '^gates only: the serving stack keeps serving \(200 from /health\)$' "G7 the last line tells the stack is serving"

# ---- G8 the phase fails in the run
reset; SKIP_GATES=0 GATES_ONLY=0 RC_CONFIG=3
( phase_gates > "$T/g8.out" 2>&1; echo "after=$?" >> "$T/g8.out" ); rc=$?
check $([ "$(/usr/bin/grep -c . "$T/marks")" = 2 ] && /usr/bin/grep -qx 'PHASE gates' "$T/marks" && /usr/bin/grep -qx 'GATES failed' "$T/marks" && \
        /usr/bin/grep -q '^after=1$' "$T/g8.out" && echo 0 || echo 1) "G8 a refused gate: PHASE gates, GATES failed, and the phase returns 1"

# ---- W1 the engine died twice in its start-up: 2, long before the timeout
reset; GROW=1 CODE=000
wait_healthy 60 2 > "$T/w1.out" 2>&1; rc=$?
check $([ "$rc" = 2 ] && echo 0 || echo 1) "W1 two deaths in the start-up end the wait with 2 (rc=$rc)"
has "$LOGSAY" 'the engine died in its start-up 2 times: no more waiting' "W1 the narrative says why"
check $([ "$(/usr/bin/grep -c 'docker logs' "$T/docker.calls")" = 2 ] && echo 0 || echo 1) "W1 the log was read twice: the second death ended it"

# ---- W2 no death, never a 200: the timeout's 1
reset; CODE=000
wait_healthy 1 2 > "$T/w2.out" 2>&1; rc=$?
check $([ "$rc" = 1 ] && echo 0 || echo 1) "W2 a boot that neither serves nor dies is waited out to the timeout (rc=$rc)"

# ---- W3 the restore's wait: no second argument, the same deaths are waited out
reset; GROW=1 CODE=000
wait_healthy 1 > "$T/w3.out" 2>&1; rc=$?
check $([ "$rc" = 1 ] && ! /usr/bin/grep -q 'no more waiting' "$LOGSAY" && [ "$(/usr/bin/grep -c 'docker logs' "$T/docker.calls")" = 0 ] && echo 0 || echo 1) \
  "W3 without the second argument the log is not read and the wait ends with the timeout's 1 (rc=$rc)"

# ---- W4 the second argument 0: off
reset; GROW=1 CODE=000
wait_healthy 1 0 > "$T/w4.out" 2>&1; rc=$?
check $([ "$rc" = 1 ] && [ "$(/usr/bin/grep -c 'docker logs' "$T/docker.calls")" = 0 ] && echo 0 || echo 1) "W4 DEAD_AFTER=0 turns the rule off (rc=$rc)"

# ---- W5 a 200 at once
reset; GROW=1 CODE=200
wait_healthy 60 2 > "$T/w5.out" 2>&1; rc=$?
check $([ "$rc" = 0 ] && [ "$(/usr/bin/grep -c 'docker logs' "$T/docker.calls")" = 0 ] && echo 0 || echo 1) "W5 a serving stack ends the wait at once, the log not read (rc=$rc)"

# ---- W6 the container is not running: 1 after six polls
reset; STATE=exited CODE=000
wait_healthy 60 2 > "$T/w6.out" 2>&1; rc=$?
check $([ "$rc" = 1 ] && [ "$(/usr/bin/grep -c 'docker inspect' "$T/docker.calls")" = 6 ] && echo 0 || echo 1) "W6 a container that is not running ends the wait after six polls (rc=$rc)"

echo "$((checks - fails)) ok, $fails failed ($checks checks)"
[ "$fails" = 0 ]
