#!/bin/bash
# guard44.sh - the guard of the server-down trial of 2026-12-14 (the
# candidate 44d15cc43d + the hand port): the FIXED guard
# (scripts/trial-guard.sh, sha16 4c1682a87b01f5ae - on the rig in bin2/),
# started detached with its environment, the way guard49.sh started it on
# 2026-12-11. It stops nothing.
# Order by the word: this one, then trial44.sh, then kept44.sh, then
# probes44.sh, then deadline44.sh (all detached, scripts/ct.sh launch).
# Knob: GUARD_GRACE (1500): the seconds a kept candidate serves - kept44.sh
# takes the storm draws in them, probes44.sh the four probes and bi_probe -
# before the guard restores production by itself.
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
G=$D/bin2/trial-guard.sh
GRACE=${GUARD_GRACE:-1500}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/guard44.out"; }
fail() { say "NOT STARTED: $*"; exit 1; }
[ -f "$G" ] || fail "the fixed guard is not at $G"
[ "$(sha256sum "$G" | cut -c1-16)" = 4c1682a87b01f5ae ] || fail "$G is $(sha256sum "$G" | cut -c1-16), not the fixed guard (4c1682a87b01f5ae)"
[ -f "$J/scripts/switch-to.sh" ] || fail "switch-to.sh is not where the restore command looks"
pgrep -f "$D/[g]uard.sh" > /dev/null && fail "a guard of the first version runs: stop it first (remove its ON file)"
pgrep -f "$D/bin2/[t]rial-guard.sh" > /dev/null && fail "the fixed guard runs already"
rm -f "$D/guard.restored"; : > "$D/guard.log"
( cd "$RUN" && env D="$D" ST="$J/trial.status" ON="$D/guard.on" GL="$D/guard.log" MARK="$D/guard.restored" \
    PROD_IMAGE=vllm-jump-test:f8d35134 \
    RESTORE_CMD="bash runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh" \
    GUARD_GRACE="$GRACE" \
    setsid nohup bash "$G" > "$D/guard-driver.out" 2>&1 < /dev/null & )
for i in 1 2 3 4 5; do [ -e "$D/guard.on" ] && break; sleep 1; done
{ [ -e "$D/guard.on" ] && pgrep -f "$D/bin2/[t]rial-guard.sh" > /dev/null; } || fail "the guard did not start: $(tail -n 2 "$D/guard-driver.out" | cut -c1-160)"
say "the fixed guard is on (grace $GRACE s): $(tail -n 1 "$D/guard.log" | cut -c1-200)"
