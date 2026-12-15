#!/bin/bash
# decode-consistency.sh <tag> [max_tokens] - decode-consistency.py on whatever
# serves: the next-token distributions along a greedy continuation as decoded
# and teacher-forced on the same boot (the teacher-forced gate reads prefill
# only; this one reads what decode computes). Output: runs/jump-next/
# decode-consistency-<tag>.out, the per-position data in dc-<tag>.json.
# With --compare <a.json> <b.json> the two files against each other.
source /root/.qwen38fn_env
D=/root/qwen38fn/runs/jump-next
if [ "${1:-}" = "--compare" ]; then
  python3 -I "$(dirname "$0")/decode-consistency.py" "$@" 2>&1 | grep -viE 'bearer|api[_-]?key'
  exit "${PIPESTATUS[0]}"
fi
OUT=$D/decode-consistency-"$1".out
{ echo "## $(date -u +%FT%TZ) stack: $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)"
  python3 -I "$(dirname "$0")/decode-consistency.py" "$@" 2>&1 | grep -viE 'bearer|api[_-]?key'
  echo "## done $(date -u +%FT%TZ)"; } > "$OUT" 2>&1
cat "$OUT"
