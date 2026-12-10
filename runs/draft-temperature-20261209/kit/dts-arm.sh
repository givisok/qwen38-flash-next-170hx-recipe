#!/bin/bash
# dts-arm.sh <tag> - one arm of the draft-temperature A/B (offer 26) on the
# serving stack, inside CT 101, detached:
#   1. what serves (image, start, restarts, the yml and the tree that are
#      bound, the draft keys of the yml as the container sees them, KV pool,
#      PLE residency)
#   2. the identity gates: the reference prompt's logprobs (the cross-boot bit
#      compare) and nd_probe --sets shape
#   3. the temperature-0 battery: runs/nd/battery.sh (std_battery, sd_bench
#      1 4, sd_bench 8)
#   4. the sampled probe (draft_probe.py) at N=1 once, N=8 twice, N=16 once
#   5. the distribution gate (draft_dist.py)
#   6. needle_1m, then one storm draw of K=4 (mix_run.py, storm_summary.py)
# Every step starts on an idle server and writes the number of finished
# requests at both ends. A request of somebody else finishing while the arm
# itself runs nothing, or a server that stays busy, is written as a FOREIGN
# line, and the arm fails.
# DRY=1: the marks, the logprob reference and a smoke probe, then exit.
# Status: runs/nd/dts/<tag>.status; the last line ARM DONE in N s | ARM FAILED.
set -u
TAG=${1:?tag}
R=/root/qwen38fn
D=$R/runs/nd/dts
B=$D/bin
ST=$D/$TAG.status
: > "$ST"
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
# shellcheck disable=SC1091
source /root/.qwen38fn_env
cd "$R" || exit 1
T0=$(date +%s)
foreign=0
STEP=start
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
errors() { docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:'; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
restarts() { docker inspect -f '{{.RestartCount}}' qwen-intel 2>/dev/null; }
gate() {  # 0: the server idle and nobody else's request finishing; 2: the rig is in use - the server did
          # not become idle in 10 min, or a request finished while nothing of this arm ran (15 s of
          # settling first: the counters are pulled by the stats loop, so an own request is counted late)
  local f1 f2 ok=0 t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 600 ]; do
    if [ "$(load)" = 0 ]; then ok=$((ok + 1)); else ok=0; fi
    [ $ok -ge 2 ] && break
    sleep 10
  done
  if [ $ok -lt 2 ]; then
    mark "FOREIGN: the server did not become idle in 10 min before $STEP (load $(load))"
    return 2
  fi
  sleep 15
  f1=$(finished); sleep 10; f2=$(finished)
  if [ "$f1" != "$f2" ] || [ "$(load)" != 0 ]; then
    mark "FOREIGN before $STEP: load $(load), $((f2 - f1)) requests finished while nothing of this arm ran"
    return 2
  fi
  return 0
}
step() {  # step <name> <command...>: the idle gate, the counters at both ends, the exit status
  local name=$1 g; shift
  STEP=$name
  gate; g=$?
  [ $g = 2 ] && foreign=$((foreign + 1))
  local f0=$(finished) t0=$(date +%s)
  "$@" > "$D/$TAG-$name.out" 2>&1
  local rc=$?
  mark "step $name: rc=$rc in $(( $(date +%s) - t0 )) s; requests finished $(( $(finished) - f0 )); load $(load); HTTP $(health)"
  return $rc
}
V=/usr/local/lib/python3.14/dist-packages/vllm
mark "arm $TAG: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}} binds {{len .HostConfig.Binds}}' qwen-intel); yml $(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/opt/stack.yml"}}{{.Source}}{{end}}{{end}}' qwen-intel); tree $(docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$V/envs.py\"}}{{.Source}}{{end}}{{end}}" qwen-intel | sed "s|/vllm/envs.py||"); KV $(docker logs qwen-intel 2>&1 | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1); PLE $(ple); HTTP $(health)"
# the two keys of the speculative block, as the container sees its yml (nothing else of it)
mark "draft keys in the yml the container serves: $(docker exec qwen-intel sh -c 'grep -cE "^  draft_sample_method: probabilistic$" /opt/stack.yml' 2>/dev/null)/$(docker exec qwen-intel sh -c 'grep -oE "^  draft_temperature_scale: [0-9.]+$" /opt/stack.yml' 2>/dev/null | tr '\n' ' ')  (probabilistic x<n> / <scale>)"

if [ "${DRY:-0}" = 1 ]; then  # the mechanics on the live server, no load: the marks, the reference, a smoke probe
  step probe-smoke python3 $B/draft_probe.py $D/$TAG-probe-smoke.json 2 1 --smoke
  mark "  smoke probe: $(grep -E 'TOTAL' "$D/$TAG-probe-smoke.out" 2>/dev/null | cut -c1-200 | tr '\n' '|')"
  mark "ARM DONE (dry) in $(( ($(date +%s) - T0) )) s; HTTP $(health)"
  exit 0
fi

step logprob-ref python3 runs/nd/pub/logprob_ref.py runs/nd/$TAG.ref.json
mark "  logprob ref: $(tail -n 1 "$D/$TAG-logprob-ref.out" 2>/dev/null | cut -c1-200)"

step nd-probe bash -c "cd $R/tools && python3 nd_probe.py $TAG --sets shape"
mark "  nd_probe: $(grep -E 'differ' "$D/$TAG-nd-probe.out" 2>/dev/null | tail -n 1 | cut -c1-200)"

step battery bash runs/nd/battery.sh $TAG
f=$(ls -t runs/nd/speed-$TAG-*.out 2>/dev/null | head -n 1)
mark "  battery: $(grep -E 'battery acceptance|aggregate tok/s|== N=1:|== N=8:' "$f" 2>/dev/null | tr '\n' '|' | cut -c1-760)"

step probe-n1 python3 $B/draft_probe.py $D/$TAG-probe-n1.json 1 1
mark "  probe N=1: $(grep -E 'TOTAL' "$D/$TAG-probe-n1.out" 2>/dev/null | cut -c1-260 | tr '\n' '|')"
step probe-n8 python3 $B/draft_probe.py $D/$TAG-probe-n8.json 8 2
mark "  probe N=8: $(grep -E 'TOTAL' "$D/$TAG-probe-n8.out" 2>/dev/null | cut -c1-260 | tr '\n' '|')"
step probe-n16 python3 $B/draft_probe.py $D/$TAG-probe-n16.json 16 1
mark "  probe N=16: $(grep -E 'TOTAL' "$D/$TAG-probe-n16.out" 2>/dev/null | cut -c1-260 | tr '\n' '|')"

step dist python3 $B/draft_dist.py $D/$TAG-dist.json
mark "  distribution gate: $(grep -c 'samples' "$D/$TAG-dist.out" 2>/dev/null) prefixes measured"

step needle bash -c "cd $R/tools && python3 needle_1m.py"
mark "  needle_1m: $(tail -n 2 "$D/$TAG-needle.out" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"

out=/root/qwen38fn/runs/gdnmix-$(date -u +%Y%m%dT%H%M%SZ)-$TAG
mkdir -p "$out"
step storm python3 runs/nd/pphop/bin/mix_run.py "$out" 1 4
python3 -I runs/nd/pphop/bin/storm_summary.py "$out" | while read -r l; do mark "  storm $l"; done

if [ "$foreign" -ge 1 ]; then mark "ARM FAILED in $(( ($(date +%s) - T0) / 60 )) min: foreign traffic in $foreign gate(s) - the rig is in use; HTTP $(health); restarts $(restarts)"
elif grep -qE 'rc=[1-9]' "$ST"; then mark "ARM FAILED in $(( ($(date +%s) - T0) / 60 )) min; HTTP $(health); restarts $(restarts); errors in the log $(errors)"
else mark "ARM DONE in $(( ($(date +%s) - T0) / 60 )) min; HTTP $(health); restarts $(restarts); errors in the log $(errors)"; fi
