#!/bin/bash
# bi-before.sh - bi_probe.py (offer 56) on the production that serves, before the trial of 2026-12-14: both sets (the default). Requests only.
D=/root/qwen38fn/runs/nd/trial-44d1-20261214
source /root/.qwen38fn_env
export QWEN38FN_API_KEY
cd /root/qwen38fn || exit 1
timeout 900 python3 runs/nd/pub/bi_probe.py prod-before-44d1 --out $D/bi-before > $D/bi-before.out 2>&1
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc" >> $D/bi-before.out
