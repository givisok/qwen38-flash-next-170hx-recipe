#!/bin/bash
# ssm-ab-arm.sh <tag> <stack.yml> [full|drift] - one arm of the SSM-state A/B.
# Runs INSIDE CT 101, detached:
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/ssm-ab/ssm-ab-arm.sh <tag> <yml> <mode> >/dev/null 2>&1 &'
# full : ab_run battery + standard gates -> ab_turns -> ab_recall -> ssm_drift std + long
# drift: ssm_drift std + long only
# Marks: /root/qwen38fn/runs/ssm-ab/<tag>.status (last line ARM DONE | ARM FAILED)
set -u
TAG=${1:?tag}; YML=${2:?yml}; MODE=${3:-full}
R=/root/qwen38fn; S=$R/runs/ssm-ab; mkdir -p "$S"
ST=$S/$TAG.status; : > "$ST"
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
# shellcheck disable=SC1091
source /root/.qwen38fn_env
http() { python3 -c "
import os, urllib.request
r = urllib.request.Request('http://127.0.0.1:8080/v1/models', headers={'Authorization': 'Bearer ' + os.environ['QWEN38FN_API_KEY']})
try:
    with urllib.request.urlopen(r, timeout=10) as x: print(x.status)
except Exception as e: print('ERR', e)
"; }
run() {  # $1 = label, rest = command (cwd tools)
  ( cd "$R/tools" && "${@:2}" ) > "$S/$TAG.$1.out" 2>&1
  mark "$1 rc=$?"
}
cd "$R" || exit 1
mark "arm $TAG mode=$MODE yml=$YML http=$(http)"
mark "container: $(docker inspect -f '{{.State.StartedAt}} {{.Config.Image}}' qwen-intel)"
mark "mounted config: $(docker inspect qwen-intel --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' | grep stack.yml)"
docker logs qwen-intel 2>&1 | grep -E "GPU KV cache size|kv cache group sizes|Available KV cache|mamba_ssm_dtype" | tail -4 | sed 's/^/   boot: /' >> "$ST"
rm -f "$R/runs/mnbt-ab/$TAG.done"
if [ "$MODE" = full ]; then
  bash "$R/tools/ab_run.sh" "$TAG" "$YML" ladder,conc,cold,logprob,contention 3 > "$S/$TAG.abrun.out" 2>&1
  mark "ab_run rc=$? done-marker=$([ -f "$R/runs/mnbt-ab/$TAG.done" ] && echo yes || echo NO)"
  run turns python3 ab_turns.py "$TAG-turns"
  run recall python3 ab_recall.py "$TAG-recall"
fi
run drift python3 ssm_drift.py "$TAG" --set std
run drift-long python3 ssm_drift.py "$TAG-long" --set long
if grep -q "rc=0" "$ST" && ! grep -qE "rc=[1-9]" "$ST"; then mark "ARM DONE"; else mark "ARM FAILED"; fi
