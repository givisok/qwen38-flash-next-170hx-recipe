#!/usr/bin/env bash
# Launch the stack on the base of 2026-12-11: the upstream nightly a7969e711d
# plus #69899, the fork with the hand-off fix (jump/fix49-pp-recv-post-at-once
# 72d3dddcf9), the gated config a1-rnull-idx.
#
# This is the stock launcher (run-qwen38fn-jump.sh beside it) with its four
# knobs - exactly what the trial of 2026-12-11 ran as its candidate
# (base-trial.sh: BASE, IMAGE, FORK and CONFIG through run-qwen38fn-jump.sh;
# runs/trial49-20261211.txt). What runs:
#   - image: vllm-jump-test:a7969e71, the upstream nightly of main a7969e711d
#     plus the test packages (docker/jump-test.Dockerfile);
#   - fork tree: the worktree /root/src/vllm-jump/fix49-post-at-once on
#     jump/fix49-pp-recv-post-at-once - the fork's increment re-ported onto
#     that base with upstream #69899 (unmaterialized blocks of the block pool
#     tracked: same-step copy-on-write hazards in the prefix cache), the
#     fork's SM80 small-M test on upstream's arm, and the fork's own fix of
#     2026-12-11, "PP: post the sampled-token receive at once" (72d3dddcf9):
#     upstream defers the sampled-token ring's receive on a non-last rank,
#     and a first stage that syncs its stream at a step's start (here: the
#     PLE row reader) then waits for the second stage at every step, so the
#     pipeline ran two stages wide (runs/offer49-20261211.txt). 34 .py files,
#     one bind each over the image's own package (the list is read from git);
#   - config: configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml - the
#     yml of the previous base with the renames the new one needs (the 12
#     sparse-attention layers by their new name), gated by
#     scripts/jump-config-check.py.
#
# Everything else - the binds, the knobs, the container - is the stock
# launcher's; this file only sets its four knobs. Rollback is the stock
# launcher's own defaults (main f8d35134 + fork a2184930ac):
#   scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh
# Both trees and both images stay on the rig.
BASE=${BASE:-a7969e711d0c399ab6e652d833873969d54ad5e4}
IMAGE=${IMAGE:-vllm-jump-test:a7969e71}
FORK=${FORK:-/root/src/vllm-jump/fix49-post-at-once}
CONFIG=${CONFIG:-/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
export BASE IMAGE FORK CONFIG
HERE=$(dirname "$(readlink -f "$0")")
exec bash "$HERE/run-qwen38fn-jump.sh" "$@"
