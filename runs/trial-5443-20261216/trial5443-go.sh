#!/bin/bash
# trial5443-go.sh - the trial launcher of the night of 2026-12-17 with the
# candidate tree's commit in its environment (scripts/ct.sh launch takes no
# argument): trial5443.sh - trial44.sh of the kit of 2026-12-14 with the
# base, the image and the two worktrees of the nightly 5443de9e - with HEAD.
# The tree: the jump/watch-20261215 worktree of the upstream watch at
# 29319c7f57, the nightly plus the hand port of 2026-12-15 as one commit.
# Order by the word (night5443.sh does it): guard5443.sh, this one,
# kept5443.sh, probes5443.sh, dc5443.sh, postwait44.sh, deadline5443.sh.
D=/root/qwen38fn/runs/nd/trial-44d1-20261214
HEAD=29319c7f57 exec bash "$D/trial5443.sh"
