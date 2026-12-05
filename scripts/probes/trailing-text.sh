#!/bin/bash
# trailing-text.sh <tag> - does the live endpoint keep text written after a
# tool call and between two calls (upstream #72084), non-stream and stream.
# Exit status 1 = at least one answer lost text.
source /root/.qwen38fn_env
OUT=/root/qwen38fn/runs/jump-next/trailing-text-"$1".out
tmp=$(mktemp)
python3 -I "$(dirname "$0")/trailing-text.py" > "$tmp" 2>&1; rc=$?
{ echo "## $(date -u +%T) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
  grep -viE 'bearer|api[_-]?key' "$tmp"
  echo "## done $(date -u +%T)"; } > "$OUT"
rm -f "$tmp"
cat "$OUT"
exit "$rc"
