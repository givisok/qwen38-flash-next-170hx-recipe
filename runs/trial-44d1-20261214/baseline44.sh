#!/bin/bash
# baseline44.sh - the server-down trial of 2026-12-14: the baseline arm on
# the serving production (the whole measurement set, about 35 min), its tag
# written to the trial directory for trial44.sh. Detached (scripts/ct.sh
# launch takes no argument), on a quiet server, after the preparation and
# the before pass. This is baseline.sh of 2026-12-11 with its directory.
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
TAG=nextbase-$(date -u +%Y%m%dT%H%M%SZ)
echo "$TAG" > "$D/baseline.tag"
cd "$RUN" || exit 1
bash "$RUN/runs/jump-next/scripts/base-arm.sh" "$TAG" > "$D/baseline-driver.out" 2>&1
echo "$(date -u +%FT%TZ) baseline arm rc=$? tag=$TAG" >> "$D/baseline-driver.out"
