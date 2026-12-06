#!/bin/bash
# ptc9.sh - offer 9's offline gates, one after another (a side container at a time: CT 101's 72 GiB hold the 47.68 GiB table locked)
cd /root/qwen38fn || exit 1
say() { echo "$(date -u +%FT%TZ) $*"; }
say "PTC9: tests on the feat worktree (the prepared miss tail)"
bash runs/nd/pub/tree_run.sh ptc-test9 /root/src/vllm-jump/feat-prefix-tok 1 "python3 -m pytest tests/renderers/test_prefix_token_cache.py -q -p no:cacheprovider"
say "tests rc=$? : $(tail -n 1 runs/nd/logs/ptc-test9.log | cut -c1-120)"
say "PTC9: the gate on the prepared tree"
EXTRA=/root/qwen38fn/runs/nd/ptc-gate EXTRA_RW=/root/qwen38fn/runs/nd/ptc-gate/rw bash runs/nd/pub/tree_run.sh ptc-gate9 /root/src/vllm-jump/feat-prefix-tok 1 "python3 /extra/ptc_gate.py --big"
say "gate on the prepared tree rc=$?"
say "PTC9: the gate on the production tree (what a miss costs there)"
EXTRA=/root/qwen38fn/runs/nd/ptc-gate bash runs/nd/pub/tree_run.sh ptc-gate-prod9 /root/src/vllm-jump/develop-next 1 "python3 /extra/ptc_gate.py --big"
say "gate on the production tree rc=$?"
say "lock: $(tr '\n' ' ' < runs/nd/ple-lock.status | cut -c1-200)"
say "PTC9 DONE"
