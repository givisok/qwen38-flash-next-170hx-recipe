#!/bin/bash
# trailing-share.sh <tag> [n] - how often the model itself writes text between
# and after tool calls (natural output, tool_choice none), n samples per prompt.
source /root/.qwen38fn_env
OUT=/root/qwen38fn/runs/jump-next/trailing-share-"$1".out
tag="$1"; shift
tmp=$(mktemp)
python3 -I "$(dirname "$0")/trailing-share.py" "$@" > "$tmp" 2>&1; rc=$?
{ echo "## $(date -u +%T) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
  grep -viE 'bearer|api[_-]?key' "$tmp"
  echo "## done $(date -u +%T)"; } > "$OUT"
rm -f "$tmp"
cat "$OUT"
exit "$rc"
