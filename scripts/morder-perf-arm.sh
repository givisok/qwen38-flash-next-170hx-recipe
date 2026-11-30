#!/bin/bash
# morder-perf-arm.sh <tag> [perf|sdbench] - price arm of the Marlin MoE
# canonical token order (runs/nondeterminism-20261130.txt). Runs INSIDE
# CT 101, detached:
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/nd/morder-perf-arm.sh <tag> <mode> >/dev/null 2>&1 &'
# perf   : ab_run ladder,conc,cold,logprob,contention x3 + the standard gates
#         (one sd_bench inside), then sd_bench 1 4 five more times
# sdbench: the five sd_bench runs only (after ssm-ab-arm.sh, which already ran
#         ab_run with the same sections)
# The fix's expected price is ~2 % of single-stream decode, and one sd_bench
# resolves less than that, so every arm gets the same five extra runs.
# Marks: /root/qwen38fn/runs/nd/<tag>.status (last line PERF ARM DONE | PERF ARM FAILED)
set -u
TAG=${1:?tag}; MODE=${2:-perf}
R=/root/qwen38fn; S=$R/runs/nd; mkdir -p "$S"
ST=$S/$TAG.status; : > "$ST"
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
YML=$R/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
# shellcheck disable=SC1091
source /root/.qwen38fn_env
cd "$R" || exit 1
mark "arm $TAG mode=$MODE"
mark "container: $(docker inspect -f '{{.State.StartedAt}}' qwen-intel) | $(docker inspect -f '{{range .Config.Env}}{{.}} {{end}}' qwen-intel | grep -o 'VLLM_MARLIN_MOE_CANONICAL_ORDER=[0-9]*' || echo 'VLLM_MARLIN_MOE_CANONICAL_ORDER unset')"
mark "marlin_moe.py bind: $(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel | grep -o '[^ ]*marlin_moe.py' || echo none)"
if [ "$MODE" = perf ]; then
  bash "$R/tools/ab_run.sh" "$TAG" "$YML" ladder,conc,cold,logprob,contention 3 > "$S/$TAG.abrun.out" 2>&1
  rc=$?
  mark "ab_run rc=$rc done-marker=$([ -f "$R/runs/mnbt-ab/$TAG.done" ] && echo yes || echo NO)"
fi
for i in 1 2 3 4 5; do
  ( cd "$R/tools" && python3 sd_bench.py 1 4 ) > "$S/$TAG.sdbench-$i.out" 2>&1
  rc=$?
  mark "sd_bench $i rc=$rc N=1 medians tok/s (code prose structured): $(awk '/N=1:/{printf "%s ", $4}' "$S/$TAG.sdbench-$i.out")"
  sleep 3
done
if grep -q "rc=0" "$ST" && ! grep -qE "rc=[1-9]" "$ST"; then mark "PERF ARM DONE"; else mark "PERF ARM FAILED"; fi
