#!/bin/bash
# interleave-probe.sh <stack-tag> <seed>  -> runs/jump-next/interleave-<stack-tag>.out
source /root/.qwen38fn_env
OUT=/root/qwen38fn/runs/jump-next/interleave-"$1".out
{
echo "## $(date -u +%T) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
python3 -I "$(dirname "$0")/interleave-probe.py" "${2:-a}" 2>&1 | grep -viE 'bearer|api[_-]?key'
echo "## done $(date -u +%T)"
} > "$OUT" 2>&1
cat "$OUT"
