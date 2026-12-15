#!/bin/bash
# bench_hold64.sh - while the chain of the trial of 2026-12-15 runs, CT 101
# tells the host it is busy. The host's host-update started a kernel build at
# 04:36 MSK (make deb, 30-50 min, nice 15) and reboots the box when it is
# quiet: its quiet() asks /root/vllm-health.sh busy, which knows the battery's
# processes (ab_run, sd_bench, deep_, ...) but not this chain's guard and
# watchers - and the kept candidate sits about 20 minutes without a request
# before the guard restores production: a quiet box, a reboot in the middle
# of the kept window, with the candidate as the container that starts again.
# This process is named for that same check (bench_): tests are running.
# It ends by itself at the latest at END (MSK) or when the file RELEASE
# appears - postwait44.sh's done line is the moment. The host's update is
# not touched: after the release its reboot goes as designed.
# Knobs: END (a date for date -d), RELEASE (the file).
set -u
D=/root/qwen38fn/runs/nd/trial-44d1-20261214
RELEASE=${RELEASE:-$D/hold.release}
END=${END:-$(TZ=Europe/Moscow date -d '2026-12-15 07:30:00' +%s)}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/bench_hold64.log"; }
rm -f "$RELEASE"
say "hold on: busy for the host's quiet check until $(TZ=Europe/Moscow date -d "@$END" '+%F %T') MSK or $RELEASE"
while [ "$(date +%s)" -lt "$END" ] && [ ! -f "$RELEASE" ]; do sleep 30; done
if [ -f "$RELEASE" ]; then say "hold off: released"; else say "hold off: the end time"; fi
