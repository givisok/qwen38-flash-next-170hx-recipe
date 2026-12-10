#!/bin/bash
# a1-chain.sh - the whole usual set (runs/nd/fix/fullchain.sh) on the serving
# stack; the tag is read from runs/nd/dts/a1-chain.tag beside it (ct.sh
# launch takes no argument). Started with: scripts/ct.sh launch /root/qwen38fn/runs/nd/dts/a1-chain.sh
cd /root/qwen38fn || exit 1
T=$(cat runs/nd/dts/a1-chain.tag 2>/dev/null)
exec bash runs/nd/fix/fullchain.sh "${T:-prod-untagged-20261210}"
