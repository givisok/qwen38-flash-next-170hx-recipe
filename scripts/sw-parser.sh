#!/bin/bash
# sw-parser.sh - the parser on the serving stack, after the switch onto main
# f8d35134 (2026-12-05). Read-only for the server. Inside CT 101, detached:
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/jump-next/scripts/sw-parser.sh >/dev/null 2>&1 </dev/null &'
# Output: runs/jump-next/sw-parser-<stamp>.out (and .status when it is over)
#   1. the deep check: api, tools, tools_more (temperature 0), notools,
#      messages, cache - and its --compare against the old stack's file
#   2. fixed raw bodies through the live parser (regex-forced output)
#   3. the hermes-style prompt through the chat endpoint, 120 answers
#   4. the target's own output at the decision point + 200 raw continuations
#   5. top-12 along the greedy path (the decode path)
#   6. the same decision point recomputed cold (the prefill path)
set -u
RUN=/root/qwen38fn
T=$RUN/tools
P=$RUN/runs/jump-next/scripts/probes
D=$RUN/runs/jump/deep
OLD_DEEP=${OLD_DEEP:-$D/nextbase-20261205T085133Z-deep.json}
# shellcheck disable=SC1091
source /root/.qwen38fn_env
S=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$RUN/runs/jump-next/sw-parser-$S.out
ST=$RUN/runs/jump-next/sw-parser-$S.status
{
  echo "## parser check on the serving stack, $S"
  docker inspect -f 'stack: {{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel
  echo "PLE: $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$RUN/runs/ple-autowarm.log" | tail -n 1)"
  echo "### 1. deep check: api tools tools_more notools messages cache"
  python3 -I "$T/jump-deepcheck.py" "sw-newprod-$S" --skip ngram,depth 2>&1
  echo "### 1b. --compare against the old stack's file ($(basename "$OLD_DEEP"))"
  python3 -I "$T/jump-deepcheck.py" --compare "$OLD_DEEP" "$D/sw-newprod-$S.json" 2>&1
  echo "### 2. fixed raw bodies through the live parser (regex-forced output)"
  bash "$P/parser-live.sh" "sw-$S"
  echo "### 3. hermes-style prompt through the chat endpoint: 120 answers"
  bash "$P/hermes-probe.sh" 120 0
  echo "### 4. the target's own output: decision-point logprobs + 200 raw sampled continuations"
  bash "$P/hermes-lp.sh" "sw-$S" 200
  echo "### 5. top-12 along the greedy path (the decode path)"
  bash "$P/hermes-path.sh" "sw-$S"
  echo "### 6. the same decision point recomputed cold (the prefill path): 30 salts, then repeats"
  bash "$P/pname-series.sh" "sw-$S" 30 | grep -vE '^  salt +[0-9]+:'
  echo "## done $(date -u +%FT%TZ)"
} > "$OUT" 2>&1
echo "over $(date -u +%FT%TZ): $OUT" > "$ST"
