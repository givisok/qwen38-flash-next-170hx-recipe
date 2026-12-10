#!/bin/bash
# w46-lane.sh <out directory> - the step time against N of whichever stack
# serves: lane_probe.py (an sd_bench wave with the server's counters around
# it) at the twelve points of production's curve of 2026-12-10 23:25 MSK -
# code at N = 1, 2, 3, 4, 6, 8; prose and structured at 1, 6, 8 - three waves
# a point, the medians in a table at the end. Requests only. The key comes
# from /root/.qwen38fn_env and goes into the Authorization header only.
set -u
O=${1:?set the output directory}
HERE=$(dirname "$(readlink -f "$0")")
source /root/.qwen38fn_env
export QWEN38FN_API_KEY
LOG=$O/lane.log
mkdir -p "$O"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
[ -s /root/qwen38fn/tools/sd_bench.py ] || { say "ABORT: /root/qwen38fn/tools/sd_bench.py is missing"; exit 1; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "ABORT: nothing serves"; exit 1; }
say "stack: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel)"
say "PLE: $(timeout 30 python3 /root/qwen38fn/tools/ple_lock.py 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1)"
for spec in code:1 code:2 code:3 code:4 code:6 code:8 prose:1 prose:6 prose:8 structured:1 structured:6 structured:8; do
  IFS=: read -r lane n <<< "$spec"
  timeout 150 python3 "$HERE/lane_probe.py" "$lane" "$n" 3 > "$O/$lane-$n.raw" 2>&1 < /dev/null
  rc=$?
  /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' "$O/$lane-$n.raw" | cut -c1-220 > "$O/$lane-$n.out"
  rm -f "$O/$lane-$n.raw"
  say "$lane N=$n rc=$rc :: $(/usr/bin/grep -E 'ms/step|ms' "$O/$lane-$n.out" | tail -n 2 | cut -c1-190 | tr '\n' ';')"
done
python3 -I "$HERE/w46-lane-table.py" "$(basename "$(dirname "$O")")/$(basename "$O")=$O" | tee -a "$LOG"
say "done"
