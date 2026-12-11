#!/bin/bash
# guard49.sh - the guard of a server-down trial of this directory: the FIXED
# guard (scripts/trial-guard.sh, sha16 4c1682a87b01f5ae - on the rig in
# bin2/), started detached with its environment, the way retry-start.sh
# started it on 2026-12-10. It stops nothing. Order by the word: this one,
# then trial49.sh, then trial49-kept.sh, then trial49-probes.sh.
#
# Why a starter (2026-12-11): trial49.sh asked for "the guard" by the path
# $D/guard.sh - and that file is the FIRST version of 2026-12-10, which
# matches the bare word of a mark; the driver writes a UTC stamp before
# every mark. That guard ran this morning, never saw KEPT, and would not
# have brought production back (runs/trial49-20261211.txt). The fixed guard
# reads the mark after the stamp; trial49.sh now asks for it by path and
# sha, and this is what starts it. The first version is renamed on the rig.
# Knob: GUARD_GRACE (900), the seconds a kept candidate serves before the
# guard restores production.
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-a796-69899
J=$RUN/runs/jump-next
G=$D/bin2/trial-guard.sh
GRACE=${GUARD_GRACE:-900}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/guard49.out"; }
fail() { say "NOT STARTED: $*"; exit 1; }
[ -f "$G" ] || fail "the fixed guard is not at $G"
[ "$(sha256sum "$G" | cut -c1-16)" = 4c1682a87b01f5ae ] || fail "$G is $(sha256sum "$G" | cut -c1-16), not the fixed guard (4c1682a87b01f5ae)"
[ -f "$J/scripts/switch-to.sh" ] || fail "switch-to.sh is not where the restore command looks"
pgrep -f "trial-a796-69899/[g]uard.sh" > /dev/null && fail "the first version of the guard runs: stop it first (remove its ON file)"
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
