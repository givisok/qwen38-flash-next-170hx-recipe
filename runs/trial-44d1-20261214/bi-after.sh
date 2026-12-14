#!/bin/bash
# bi-after.sh - bi_probe.py (offer 56) on the production that is back after
# the trial of 2026-12-14: both sets (the default). Requests only.
# post44.sh ran it once without the key in its environment (rc=2 at once: "NO
# READING | decode: not run | split: not run"; kept as bi-after.rc2-nokey.*).
D=/root/qwen38fn/runs/nd/trial-44d1-20261214
source /root/.qwen38fn_env
cd /root/qwen38fn || exit 1
[ -n "${QWEN38FN_API_KEY:-}" ] || { echo "$(date -u +%FT%TZ) NOT STARTED: the key is not in the environment after the env file" > $D/bi-after.out; exit 1; }
timeout 900 python3 runs/nd/pub/bi_probe.py prod-after-44d1 --out $D/bi-after > $D/bi-after.out 2>&1
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc" >> $D/bi-after.out
