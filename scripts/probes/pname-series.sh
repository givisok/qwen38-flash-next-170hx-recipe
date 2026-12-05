#!/bin/bash
# pname-series.sh <stack-tag> <n_salts>
source /root/.qwen38fn_env
OUT=/root/qwen38fn/runs/jump-next/pname-series-"$1".out
{ echo "## $(date -u +%FT%TZ) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
  python3 -I "$(dirname "$0")/pname-series.py" "$1" "${2:-30}" 2>&1 | grep -viE 'bearer|api[_-]?key'
  echo "## done $(date -u +%FT%TZ)"; } > "$OUT" 2>&1
cat "$OUT"
