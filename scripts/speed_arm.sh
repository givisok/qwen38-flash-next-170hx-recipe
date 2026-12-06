#!/bin/bash
# Repo copy of the rig's /root/qwen38fn/runs/nd/pub/speed_arm.sh (paths inside are the rig's).
# speed_arm.sh <tag> - the speed arm of an A/B on the serving stack (the
# measurement set of the fresh-boot A/Bs since 2026-12-05): the battery
# (std_battery, sd_bench 1 4, sd_bench 8), prose waves with the server's
# counters, the prose answers' fingerprints, code waves, prose waves again,
# sd_bench 8 twice. Lines start with "## ". The key stays in the environment.
source /root/.qwen38fn_env
cd /root/qwen38fn
echo "## $(date -u +%FT%TZ) stack: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel) tree $(git -C /root/src/vllm-jump/develop-next log -1 --format=%h)"
load() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics \
  | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
echo "## load $(load)"
echo "## battery"; bash runs/nd/battery.sh "$1" 2>&1 | cut -c1-220
echo "## prose x6"; python3 tools/lane_probe.py prose 8 6 2>&1 | grep -E '^==' | cut -c1-220
echo "## prose fingerprints"; python3 tools/prose_fp.py 2 2>&1 | grep -E '^==' | cut -c1-220
echo "## code x3"; python3 tools/lane_probe.py code 8 3 2>&1 | grep -E '^==' | cut -c1-220
echo "## prose x4 again"; python3 tools/lane_probe.py prose 8 4 2>&1 | grep -E '^==' | cut -c1-220
for i in 1 2; do echo "## sd_bench 8 run $i: $(python3 tools/sd_bench.py 8 2>&1 | grep -E 'N=8' | grep -oE 'median [0-9.]+|aggregate [0-9.]+' | awk '{printf "%s ", $2}')"; done
echo "## load at end $(load)"
echo "## over $(date -u +%FT%TZ)"
