#!/bin/bash
# jump-deepcheck.sh <tag> [depths] - the deep check of whichever stack is
# serving, in CT 101, against the live server on :8080.
#
#   scripts/jump-deepcheck.py   tool calls, the tools-less guard, /v1/messages,
#                               the n-gram copy test, speculation and speed at
#                               depth with CPU/GPU sampling, the cache turnaround
#   then the kit's probes the base-jump battery does not run:
#     needle_deep.py            needle at 120k
#     ab_resume_decode.py       decode speed and acceptance on a resumed turn
#     ab_stress.py              4 agents in parallel, long replies, recall
#     sd_bench.py 1 4 (x2)      decode, to see the run-to-run spread
#     std_battery.py            solo, N=6, cold 32k, needle 64k, greedy x2
#     ab_retokenize_think/tool  does a reply come back as the same token ids
#                               (inside the container)
#
# Everything lands in /root/qwen38fn/runs/jump/deep/<tag>/ (summary.txt has
# one line per probe with its exit code); the deep check's own files are
# runs/jump/deep/<tag>.{json,txt}. Compare two tags:
#   python3 tools/jump-deepcheck.py --compare runs/jump/deep/<old>.json runs/jump/deep/<new>.json
set -u
TAG=${1:?tag}
DEPTHS=${2:-64000,262144,1040000}
RUN=/root/qwen38fn
T=$RUN/tools
DEEP=$RUN/runs/jump/deep
D=$DEEP/$TAG
mkdir -p "$D"
# shellcheck disable=SC1091
source /root/.qwen38fn_env
export QWEN38FN_API_KEY

run() {  # $1 = name, $2 = stdin file or -, rest = command
  local name=$1 stdin=$2; shift 2
  echo "== $name $(date -u +%FT%TZ)" >> "$D/summary.txt"
  local t0=$(date +%s)
  if [ "$stdin" = - ]; then
    ( "$@" ) > "$D/$name.out" 2>&1 < /dev/null
  else
    ( "$@" ) > "$D/$name.out" 2>&1 < "$stdin"
  fi
  echo "   rc=$? in $(( $(date +%s) - t0 )) s" >> "$D/summary.txt"
}

echo "== deepcheck $TAG $(date -u +%FT%TZ): $(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null)" > "$D/summary.txt"
run deepcheck - python3 -I "$T/jump-deepcheck.py" "$TAG" --depths "$DEPTHS" --out "$DEEP"
cp -f "$DEEP/$TAG.txt" "$D/deepcheck.txt" 2>/dev/null
run needle120k - python3 "$T/needle_deep.py"
run resume_decode - python3 "$T/ab_resume_decode.py" "$TAG-resdec" 4 2500
run stress - python3 "$T/ab_stress.py" "$TAG-stress" 4 2200
run sd_bench_1 - python3 "$T/sd_bench.py" 1 4
run sd_bench_2 - python3 "$T/sd_bench.py" 1 4
run std_battery - python3 "$T/std_battery.py"
run retok_think "$T/ab_retokenize_think.py" docker exec -i qwen-intel python3 - low 900
run retok_tool "$T/ab_retokenize_tool.py" docker exec -i qwen-intel python3 - low 1200
echo "== $TAG done $(date -u +%FT%TZ)" >> "$D/summary.txt"
cat "$D/summary.txt"
