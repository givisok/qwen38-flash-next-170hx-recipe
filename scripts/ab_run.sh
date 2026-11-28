#!/bin/bash
# One A/B arm of the max-num-batched-tokens experiment. Runs INSIDE CT 101.
# usage: ab_run.sh <tag> <stack.yml> [sections] [reps]
# Log + done marker: /root/qwen38fn/runs/mnbt-ab/<tag>.log | .done
set -u
TAG=${1:?tag}
YML=${2:?stack yml}
SECT=${3:-ladder,conc,cold,logprob,contention}
REPS=${4:-5}
RUN=/root/qwen38fn
OUT=$RUN/runs/mnbt-ab
mkdir -p "$OUT"
LOG=$OUT/$TAG.log
rm -f "$OUT/$TAG.done"
# shellcheck disable=SC1091
source /root/.qwen38fn_env

gpus() {
  nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks.sm,clocks.mem \
    --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable in CT"
}

{
  echo "== ab_run tag=$TAG yml=$YML sections=$SECT reps=$REPS"
  echo "== start $(date -u +%FT%TZ)"
  gpus
  echo "== scheduler knobs in $YML"
  grep -nE '^(max-num-batched-tokens|block-size|long-prefill-token-threshold|prefix-match-unit|prefix-cache-retention-interval|async-scheduling|mamba-cache-mode|max-num-seqs|enable-chunked-prefill|max-model-len|pipeline-parallel-size):' "$YML"
  echo "== container"
  docker inspect qwen-intel --format 'started={{.State.StartedAt}} status={{.State.Status}} restart={{.HostConfig.RestartPolicy.Name}}'
  echo "== stack.yml mounted into the container"
  docker inspect qwen-intel --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' | grep -E 'stack\.yml'
  echo "== PLE residency BEFORE"
  python3 "$RUN/tools/ple_resident.py"
  echo "== PLE state for this arm: drop stale weight pages, warm the table ($(date -u +%T))"
  python3 "$RUN/tools/ple_resident.py" --drop-weights --warm

  echo; echo "== battery: ab_batt"
  SMOKE=""
  case "$TAG" in smoke*) SMOKE="--smoke" ;; esac   # tiny sizes, for plumbing checks
  python3 "$RUN/tools/ab_batt.py" "$TAG" --sections "$SECT" --reps "$REPS" --yml "$YML" $SMOKE
  echo "rc=$?"

  if [ "$REPS" -gt 1 ]; then   # the standard gates, full runs only
    echo; echo "== PLE residency before the standard gates"
    python3 "$RUN/tools/ple_resident.py"
    echo; echo "== battery: std_battery"
    python3 "$RUN/tools/std_battery.py"
    echo "rc=$?"
    echo; echo "== battery: sd_bench 1 4"
    python3 "$RUN/tools/sd_bench.py" 1 4
    echo "rc=$?"
    echo; echo "== battery: needle_1m"
    python3 "$RUN/tools/needle_1m.py"
    echo "rc=$?"
  fi

  echo; echo "== PLE residency END"
  python3 "$RUN/tools/ple_resident.py"
  gpus
  echo "== done $(date -u +%FT%TZ)"
} > "$LOG" 2>&1
touch "$OUT/$TAG.done"
