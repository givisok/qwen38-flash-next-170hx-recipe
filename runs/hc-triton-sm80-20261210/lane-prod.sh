#!/bin/bash
# lane-prod.sh - production's step time against N, the baseline for the
# py-spy window (offer 46): lane_probe (an sd_bench wave with the server's
# counters around it) at N = 1, 2, 3, 4, 6, 8 on the code lane and at
# 1, 6, 8 on prose and structured. Requests only; the config is not touched.
D=/root/qwen38fn/runs/nd/trial-a796-69899
source /root/.qwen38fn_env
export QWEN38FN_API_KEY
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/lane-prod.log"; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "ABORT: production is not serving"; exit 1; }
[ -s /root/qwen38fn/tools/sd_bench.py ] || { say "ABORT: /root/qwen38fn/tools/sd_bench.py is missing"; exit 1; }
say "stack: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel)"
for spec in code:1 code:2 code:3 code:4 code:6 code:8 prose:1 prose:6 prose:8 structured:1 structured:6 structured:8; do
  IFS=: read -r lane n <<< "$spec"
  python3 "$D/lane_probe.py" "$lane" "$n" 3 > "$D/lane-prod-$lane-$n.raw" 2>&1 < /dev/null
  rc=$?
  /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' "$D/lane-prod-$lane-$n.raw" | cut -c1-220 > "$D/lane-prod-$lane-$n.out"
  rm -f "$D/lane-prod-$lane-$n.raw"
  say "$lane N=$n rc=$rc :: $(/usr/bin/grep -E 'per step|ms' "$D/lane-prod-$lane-$n.out" | tail -n 2 | cut -c1-190 | tr '\n' ';')"
done
say "done"
