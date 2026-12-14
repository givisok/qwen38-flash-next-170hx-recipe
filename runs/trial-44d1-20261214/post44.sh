#!/bin/bash
# post44.sh - after the server-down trial of 2026-12-14, on the production
# that is back (it serves meanwhile): is production itself, and what is its
# step time now? Run by postwait44.sh once production serves with its image
# (or by hand, detached: scripts/ct.sh launch takes no argument). This is
# w49-post.sh of 2026-12-11 with the names of this trial, a fourth step and
# its exit status:
#   1. the references: the four probes of the kept window (prod-refs.sh)
#   2. the teacher-forced logprobs of this boot against the baseline arm's
#      (after.sh: bit for bit when the stack is the same)
#   3. the step time against N (w46-lane.sh) and one draw (K=6, with the
#      storm), read against the before pass
#   4. bi_probe.py on this boot (the control under the same load as the
#      candidate's). It needs the key in its environment, read from ENV_FILE
#      the way probes44.sh reads it; without the key the step is NOT RUN.
# The exit status is 1 when a step failed or did not run. (The first version,
# 2026-12-14 20:42: run without the key: bi_probe left rc=2 at once, "NO
# READING | decode: not run | split: not run", under "POSTWAIT DONE rc=0";
# the reading was taken again by hand, bi-after.sh.)
# Nothing here touches the config, the container or the trees.
# Knobs for a mock test (tests/trial44-post-mock-test.sh): RUN, PROD_IMAGE,
# BI, ENV_FILE.
set -u
RUN=${RUN:-/root/qwen38fn}
D=$RUN/runs/nd/trial-44d1-20261214
W=$D/w46
LOG=$W/post44.log
PROD_IMAGE=${PROD_IMAGE:-vllm-jump-test:f8d35134}
BI=${BI:-$RUN/runs/nd/pub/bi_probe.py}
ENV_FILE=${ENV_FILE:-/root/.qwen38fn_env}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
mkdir -p "$W"
bad=0
[ "$(health)" = 200 ] || { say "ABORT: nothing serves: the post checks are not run"; exit 1; }
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel)" = "$PROD_IMAGE" ] || { say "ABORT: the serving container is not on $PROD_IMAGE"; exit 1; }
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || { say "ABORT: another container runs: the post checks are not run"; exit 1; }
Y=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{.Destination}}{{println}}{{end}}' qwen-intel | awk '$2 ~ /stack\.yml$/ {print $1}' | head -n 1)
say "post: image $PROD_IMAGE, $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); the yml mounted: $(basename "$Y") sha16 $(sha256sum "$Y" 2>/dev/null | cut -c1-16); PLE: $(timeout 30 python3 "$RUN/tools/ple_lock.py" 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1)"
[ -d "$W/after44/lane" ] && mv -f "$W/after44" "$W/after44.$(date -u +%Y%m%dT%H%M%SZ)"
say "1/4 the references (prod-refs.sh)"
( cd "$RUN" && bash "$D/bin2/prod-refs.sh" "$D" ) >> "$LOG" 2>&1; rc=$?
say "prod-refs rc=$rc"; [ "$rc" = 0 ] || bad=$((bad + 1))
say "2/4 the logprobs of this boot against the baseline arm's (after.sh)"
timeout 2700 bash "$D/after.sh" >> "$LOG" 2>&1; rc=$?
say "after.sh rc=$rc"; [ "$rc" = 0 ] || bad=$((bad + 1))
say "3/4 the step time against N after the window, then one draw"
timeout 900 bash "$W/w46-lane.sh" "$W/after44/lane" >> "$LOG" 2>&1; rc=$?
say "the lane pass rc=$rc"; [ "$rc" = 0 ] || bad=$((bad + 1))
timeout 400 bash "$W/w46-draws.sh" "$W/after44" 6:540000 >> "$LOG" 2>&1; rc=$?
say "the draw rc=$rc"; [ "$rc" = 0 ] || bad=$((bad + 1))
say "4/4 bi_probe on this boot"
if [ ! -f "$BI" ]; then
  say "bi_probe NOT RUN: bi_probe.py is not at $BI"; bad=$((bad + 1))
else
  [ -f "$ENV_FILE" ] && . "$ENV_FILE"
  export QWEN38FN_API_KEY=${QWEN38FN_API_KEY:-}
  if [ -z "$QWEN38FN_API_KEY" ]; then
    say "bi_probe NOT RUN: the key is not in the environment after $ENV_FILE"; bad=$((bad + 1))
  else
    ( cd "$RUN" && timeout 900 python3 "$BI" prod-after-44d1 --out "$D/bi-after" ) > "$D/bi-after.out" 2>&1; rc=$?
    say "bi_probe rc=$rc :: $(tail -n 1 "$D/bi-after.out" | grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-300)"
    [ "$rc" = 0 ] || bad=$((bad + 1))
  fi
fi
say "post done: health $(health); steps failed or not run: $bad; $(python3 -I "$W/w46-lane-table.py" "before=$W/before/lane" "after=$W/after44/lane" 2>/dev/null | sed -n '/ms a step against/,$p' | tr '\n' '|' | cut -c1-700)"
[ "$bad" = 0 ]
