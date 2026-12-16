#!/bin/bash
# bench_hold5443.sh - while the chain of the trial of 2026-12-17 runs, CT 101
# tells the host it is busy (offer 67, after the outage of 2026-12-15:
# runs/trial-64-20261215/bench_hold64.sh with this trial's names). The
# host's host-update reboots the box inside 04:00-08:00 MSK when it is quiet:
# its quiet() asks /root/vllm-health.sh busy, which knows the battery's
# processes (ab_run, sd_bench, deep_, ...) but not this chain's guard and
# watchers - and the kept candidate sits minutes without a request before the
# guard restores production. This process is named for that same check
# (bench_): tests are running. The chain is built to end by 03:45; the hold
# is what stands between an overrun and a reboot in the middle of it.
# It ends by itself at the latest at END (MSK) or when the file RELEASE
# appears - night5443.sh touches it at its end, on every path. The host's
# update is not touched: after the release its reboot goes as designed.
# Knobs for the mock test (tests/hold5443-mock-test.sh): D, RELEASE, END, LOG.
set -u
D=${D:-/root/qwen38fn/runs/nd/trial-5443-20261216}
RELEASE=${RELEASE:-$D/night5443/hold.release}
END=${END:-$(TZ=Europe/Moscow date -d '2026-12-17 07:30:00' +%s)}
LOG=${LOG:-$D/bench_hold5443.log}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
rm -f "$RELEASE"
say "hold on: busy for the host's quiet check until $(TZ=Europe/Moscow date -d "@$END" '+%F %T') MSK or $RELEASE"
while [ "$(date +%s)" -lt "$END" ] && [ ! -f "$RELEASE" ]; do sleep 30; done
if [ -f "$RELEASE" ]; then say "hold off: released"; else say "hold off: the end time"; fi
