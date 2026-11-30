#!/bin/bash
# qdm-arm.sh <tag> [needle] - one arm of the #58449 trial (QSA draft metadata
# update), runs INSIDE CT 101, detached:
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/nd/qdm-arm.sh <tag> [needle] >/dev/null 2>&1 &'
# 1. marks: container start, the qsa_indexer bind, KV pool; the server must be idle
# 2. 6 x sd_bench 1 4, each between two /metrics snapshots -> steps, ms per
#    verification step, mean acceptance length (qdm_metrics.py)
# 3. one 6000-token request while py-spy samples the first and the last worker
#    (--nonblocking: it reads the stacks and never stops the process) -> share
#    of the samples per draft-path function (qdm_pyspy_report.py)
# 4. nd_probe --sets shape (prompt logprobs for the bit-compare across builds)
# 5. with "needle": needle_1m (the trial arm's gate)
# Marks: /root/qwen38fn/runs/nd/<tag>.status (last line ARM DONE | ARM FAILED)
set -u
TAG=${1:?tag}; NEEDLE=${2:-}
R=/root/qwen38fn; S=$R/runs/nd; T=$R/tools; mkdir -p "$S"
ST=$S/$TAG.status; : > "$ST"
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
# shellcheck disable=SC1091
source /root/.qwen38fn_env
cd "$R" || exit 1
Q=$S/qdm_metrics.py
mark "arm $TAG"
mark "container: $(docker inspect -f '{{.State.StartedAt}}' qwen-intel)"
mark "qsa_indexer bind: $(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel | grep -o '[^ ]*common/qsa_indexer.py' | tr '\n' ' ')"
mark "KV pool: $(docker logs qwen-intel 2>&1 | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1)"
mark "running requests: $(python3 "$Q" running)"
python3 "$Q" snap "$S/$TAG.m0.json"; sleep 5
python3 "$Q" snap "$S/$TAG.m0b.json"
mark "idle check over 5 s: $(python3 "$Q" delta "$S/$TAG.m0.json" "$S/$TAG.m0b.json")"
for i in 1 2 3 4 5 6; do
  python3 "$Q" snap "$S/$TAG.pre$i.json"
  ( cd "$T" && python3 sd_bench.py 1 4 ) > "$S/$TAG.sdbench-$i.out" 2>&1
  rc=$?
  python3 "$Q" snap "$S/$TAG.post$i.json"
  mark "sd_bench $i rc=$rc N=1 medians tok/s (code prose structured): $(awk '/N=1:/{printf "%s ", $4}' "$S/$TAG.sdbench-$i.out")| $(python3 "$Q" delta "$S/$TAG.pre$i.json" "$S/$TAG.post$i.json")"
  sleep 3
done
PP0=$(pgrep -f '^VLLM::Worker_PP0' | head -1); PP2=$(pgrep -f '^VLLM::Worker_PP2' | head -1)
mark "pids: PP0=$PP0 PP2=$PP2"
python3 "$Q" snap "$S/$TAG.py0.json"
python3 "$S/qdm_load.py" > "$S/$TAG.load.out" 2>&1 &
sleep 4
for p in $PP0 $PP2; do
  "$S/py-spy" record --pid "$p" --nonblocking --threads --idle --rate 100 --duration 22 --format raw --output "$S/$TAG.pyspy-$p.raw" > "$S/$TAG.pyspy-$p.log" 2>&1 &
done
wait
python3 "$Q" snap "$S/$TAG.py1.json"
mark "py-spy window: load=$(tr '\n' ' ' < "$S/$TAG.load.out") | $(python3 "$Q" delta "$S/$TAG.py0.json" "$S/$TAG.py1.json")"
for p in $PP0 $PP2; do
  mark "py-spy pid $p: $(python3 "$S/qdm_pyspy_report.py" "$S/$TAG.pyspy-$p.raw" | tr '\n' '|')"
done
( cd "$T" && python3 nd_probe.py "$TAG" --sets shape ) > "$S/$TAG.probe.out" 2>&1
mark "nd_probe rc=$? : $(grep -E 'differ' "$S/$TAG.probe.out" | tail -n 1 | cut -c1-200)"
if [ "$NEEDLE" = needle ]; then
  ( cd "$T" && python3 needle_1m.py ) > "$S/$TAG.needle.out" 2>&1
  mark "needle_1m rc=$? : $(tail -n 2 "$S/$TAG.needle.out" | tr '\n' ' ' | cut -c1-200)"
fi
if grep -qE "rc=[1-9]|ARM FAILED" "$ST"; then mark "ARM FAILED"; else mark "ARM DONE"; fi
