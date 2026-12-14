#!/bin/bash
# before44.sh - on the production that serves, before the server-down trial of
# 2026-12-14: the step time against N (w46-lane.sh) and one storm draw (K=6,
# a cold 139k-token prompt beside six decoders). The after pass (post44.sh)
# takes the same two on the production that is back and reads them together.
# Requests and py-spy only: nothing here touches the config, the container or
# the trees. Detached (scripts/ct.sh launch takes no argument), on a quiet
# server, before the baseline arm (base-arm.sh).
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
W=$D/w46
LOG=$D/before44.log
PROD_IMAGE=vllm-jump-test:f8d35134
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
[ "$(health)" = 200 ] || { say "ABORT: nothing serves: the before pass is not taken"; exit 1; }
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel)" = "$PROD_IMAGE" ] || { say "ABORT: the serving container is not on $PROD_IMAGE"; exit 1; }
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || { say "ABORT: another container runs: the before pass is not taken"; exit 1; }
say "before: image $PROD_IMAGE, $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); PLE: $(timeout 30 python3 "$RUN/tools/ple_lock.py" 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1)"
[ -d "$W/before/lane" ] && mv -f "$W/before" "$W/before.$(date -u +%Y%m%dT%H%M%SZ)"
say "1/2 the step time against N"
timeout 900 bash "$W/w46-lane.sh" "$W/before/lane" >> "$LOG" 2>&1; say "the lane pass rc=$?"
say "2/2 one draw (K=6, with the storm)"
timeout 400 bash "$W/w46-draws.sh" "$W/before" 6:540000 >> "$LOG" 2>&1; say "the draw rc=$?"
say "before done: health $(health); $(python3 -I "$W/w46-lane-table.py" "before=$W/before/lane" 2>/dev/null | sed -n '/ms a step against/,$p' | tr '\n' '|' | cut -c1-700)"
