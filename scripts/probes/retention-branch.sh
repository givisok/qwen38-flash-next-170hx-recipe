#!/bin/bash
# retention-branch.sh <tag> [cut ...] - where a request that branches off a
# cached long prompt resumes (prefix-cache-retention-interval on the stack).
source /root/.qwen38fn_env
OUT=/root/qwen38fn/runs/jump-next/retention-branch-"$1".out
tag="$1"; shift
{ echo "## $(date -u +%T) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
  echo "## config: $(grep -E '^\s*prefix-cache-retention-interval\s*:' /root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml | tr -s ' ' || true) | $(grep -E '^\s*prefix-match-unit\s*:' /root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml | tr -s ' ')"
  python3 -I "$(dirname "$0")/retention-branch.py" "$@" 2>&1 | grep -viE 'bearer|api[_-]?key'
  echo "## done $(date -u +%T)"; } > "$OUT" 2>&1
cat "$OUT"
