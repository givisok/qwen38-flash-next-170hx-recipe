#!/bin/bash
# hermes-probe.sh <n_normal> <n_raw>
source /root/.qwen38fn_env
echo "## $(date -u +%T) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
python3 -I "$(dirname "$0")/hermes-probe.py" "${1:-40}" "${2:-40}"
echo "## done $(date -u +%T)"
