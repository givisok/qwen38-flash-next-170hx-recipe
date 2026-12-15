#!/bin/bash
# trial64-go.sh - the word for the server-down trial of 2026-12-15 (the
# candidate of 12-14 with the revert of #72079 and a guard test for it, as
# one commit on the nightly 44d15cc43d: 8315dd3703 on jump/trial-64, the
# tree of jump/w62-r1 at cf759375f4; the first squash, 7586e02d64, carried
# a guard that failed on a GPU - inspect.getsource on a JITFunction), as a
# detached script: trial44.sh with HEAD and FORK of this tree. Everything
# else is the kit of 2026-12-14 as it ran - the same directory on the rig,
# the same tested scripts (guard44.sh, kept44.sh, probes44.sh, postwait44.sh,
# deadline44.sh), the same gated config.
HEAD=8315dd3703 FORK=/root/src/vllm-jump/trial-64 exec bash /root/qwen38fn/runs/nd/trial-44d1-20261214/trial44.sh
