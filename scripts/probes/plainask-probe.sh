#!/bin/bash
# plainask-probe.sh <n>
source /root/.qwen38fn_env
{ echo "## $(date -u +%FT%TZ) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
  python3 -I "$(dirname "$0")/plainask-probe.py" "${1:-60}" 2>&1 | grep -viE 'bearer|api[_-]?key'
  echo "## done $(date -u +%FT%TZ)"; } > "/root/qwen38fn/runs/jump-next/plainask-${1:-60}.out" 2>&1
cat "/root/qwen38fn/runs/jump-next/plainask-${1:-60}.out"
