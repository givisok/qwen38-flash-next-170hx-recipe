#!/bin/bash
# w49-post.sh - after a window of offer 49, on the production that is back (it
# serves meanwhile): is production itself, and what is its step time now? Run
# by scripts/second-boot.sh as its PROD_REFS command (phase 4), or by hand.
# It is w46-post.sh with its own output names, so the after pass of 2026-12-11
# 00:5x MSK stays as it was written:
#   1. the references: the window's four probes (prod-refs.sh)
#   2. the teacher-forced logprobs of this boot against the baseline arm's
#      (after.sh of the trial's directory: bit for bit when the stack is the same)
#   3. the step time against N (w46-lane.sh) and one draw (K=6, with the storm)
# Nothing here touches the config, the container or the trees.
set -u
RUN=/root/qwen38fn
D=${D:-/root/qwen38fn/runs/nd/trial-a796-69899}
W=$D/w46
HERE=$(dirname "$(readlink -f "$0")")
LOG=$W/post49.log
PROD_IMAGE=${PROD_IMAGE:-vllm-jump-test:f8d35134}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
mkdir -p "$W"
[ "$(health)" = 200 ] || { say "ABORT: nothing serves: the post checks are not run"; exit 1; }
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel)" = "$PROD_IMAGE" ] || { say "ABORT: the serving container is not on $PROD_IMAGE"; exit 1; }
Y=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{.Destination}}{{println}}{{end}}' qwen-intel | awk '$2 ~ /stack\.yml$/ {print $1}' | head -n 1)
say "post: image $PROD_IMAGE, $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); the yml mounted: $(basename "$Y") sha16 $(sha256sum "$Y" 2>/dev/null | cut -c1-16)"
[ -d "$W/after49/lane" ] && mv -f "$W/after49" "$W/after49.$(date -u +%Y%m%dT%H%M%SZ)"
say "1/3 the references (prod-refs.sh)"
( cd "$RUN" && bash "$HERE/prod-refs.sh" "$D" ) >> "$LOG" 2>&1; say "prod-refs rc=$?"
say "2/3 the logprobs of this boot against the baseline arm's (after.sh)"
timeout 2700 bash "$D/after.sh" >> "$LOG" 2>&1; say "after.sh rc=$?"
say "3/3 the step time against N after the window, then one draw"
timeout 900 bash "$HERE/w46-lane.sh" "$W/after49/lane" >> "$LOG" 2>&1; say "the lane pass rc=$?"
timeout 400 bash "$HERE/w46-draws.sh" "$W/after49" 6:540000 >> "$LOG" 2>&1; say "the draw rc=$?"
say "post done: health $(health); $(python3 -I "$HERE/w46-lane-table.py" "before=$W/before/lane" "after=$W/after49/lane" 2>/dev/null | sed -n '/ms a step against/,$p' | tr '\n' '|' | cut -c1-700)"
