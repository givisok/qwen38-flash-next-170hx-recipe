#!/bin/bash
# dts-pull.sh <local dir> - the trial's results from the rig in one trip
# (workstation only): runs/nd/dts/<tag>.status, the probe and distribution
# jsons, the step outputs, trial.status, and the batteries'
# runs/nd/speed-dts-*.out. The arms' ymls are never pulled (they carry the key).
set -euo pipefail
REC=${REC:-/home/givis/ZCodeProject/qwen38-flash-next-170hx-recipe}
OUT=${1:?local dir}
mkdir -p "$OUT"
CMD='cd /root/qwen38fn/runs/nd && tar -czf - --transform 's,^speed-,dts/speed-,' --ignore-failed-read dts/trial.status dts/dts-*.status dts/*-probe-n*.json dts/*-dist.json dts/*-nd-probe.out dts/*-needle.out dts/arm-*.out dts/switch-*.out dts/rollback-*.out dts/suites.status dts/gputests.status dts/configcheck.out dts/*-storm*.out dts/*-dist.out dts/*-probe-n*.out speed-dts-*.out 2>/dev/null | base64 -w0'
B64=$(bash "$REC/scripts/ct.sh" exec "$CMD" | tail -n 1)
# flat: dts/<tag>.status and speed-<tag>-*.out in one dir, as dts_cmp.py expects
printf '%s' "$B64" | base64 -d | tar -xzf - -C "$OUT" --strip-components=1
ls "$OUT" | wc -l | sed 's/^/files: /'
ls "$OUT" | /usr/bin/grep -c '^speed-' | sed 's/^/battery files: /' || true
