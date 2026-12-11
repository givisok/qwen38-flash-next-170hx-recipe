#!/bin/bash
# restore49.sh - 2026-12-11, by hand: production back from the kept candidate
# once trial49-hand.sh has taken its readings (the mark trial49/hand.done),
# through the hardened switch-to.sh - the command the guard of this trial
# carries. The guard is taken off first: it is the first version, which
# matches the bare word of a mark, and so it never saw this trial's KEPT
# (runs/trial49-20261211.txt). The wait for the mark ends by itself after
# WAIT seconds, or when nothing serves three polls running. After SWITCHED
# nothing else is started here: which post pass runs is decided on the
# trial's compare (w49-post.sh on the old production, or the switch).
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-a796-69899}
J=${J:-$RUN/runs/jump-next}
WAIT=${WAIT:-840}
POLL=${POLL:-5}
LOG=$D/restore49.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
healthy() { [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; }
rm -f "$D/guard.on"   # the guard off by hand
t0=$(date +%s); bad=0
while [ ! -e "$D/trial49/hand.done" ] && [ $(( $(date +%s) - t0 )) -lt "$WAIT" ]; do
  sleep "$POLL"
  if healthy; then bad=0; else bad=$((bad + 1)); fi
  [ "$bad" -lt 3 ] || { say "nothing serves three polls running: production comes back now"; break; }
done
if [ -e "$D/trial49/hand.done" ]; then say "the readings on the candidate are taken ($(( $(date +%s) - t0 )) s): production comes back"
else say "no mark of the readings after $(( $(date +%s) - t0 )) s: production comes back"; fi
sleep 25   # the guard's poll: it leaves by itself once its file is gone
pgrep -f "$D/[g]uard.sh" > /dev/null && say "the guard still runs after its file was taken"
( cd "$RUN" && bash "$J/scripts/switch-to.sh" run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh ) >> "$LOG" 2>&1
rc=$?
s=$(ls -t "$J"/switch-*.status 2>/dev/null | head -n 1)
say "the switch ended rc=$rc; its last line: $(tail -n 1 "$s" 2>/dev/null | cut -c1-170)"
say "done: image $(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null), health $(healthy && echo 200 || echo down)"
touch "$D/restore49.done"
