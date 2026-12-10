#!/bin/bash
# a1-go.sh - the switch of the a1 rollout: the production launcher (its
# CONFIG default is the prod yml, now the a1 one) with the fallback of the
# yml before a1. Started with: scripts/ct.sh launch /root/qwen38fn/runs/nd/dts/a1-go.sh
cd /root/qwen38fn || exit 1
exec bash runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh
