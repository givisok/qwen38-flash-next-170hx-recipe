#!/bin/bash
# keep-5443de9e.sh - on the rig this file is /root/qwen38fn/runs/nd/keep-5443de9e.sh:
# the server-down trial of 2026-12-17 (runs/trial-5443-20261216/) runs on the
# candidate of 2026-12-15 - the image vllm-jump-test:5443de9e, the worktrees
# watch-20261215-stock and watch-20261215-fork. The upstream watch's retention
# (scripts/upstream-prep.sh) removes the test image of every candidate older
# than the newest tested one, with its worktrees and its branch - except an
# image that a script of runs/nd/, runs/nd/fix, runs/nd/pub or a launcher
# names. As soon as a newer nightly is tested (any tick of the watch), this
# candidate is that older one: this file is the name that keeps it until the
# trial is over and read. It prints the candidate's image and exits 0.
# Remove it then.
echo vllm-jump-test:5443de9e
