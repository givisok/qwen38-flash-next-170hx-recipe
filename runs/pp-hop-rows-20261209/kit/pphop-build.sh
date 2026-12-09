#!/bin/bash
# pphop-build.sh - on CT 101: the feature branch of the PP hop without its
# per-step metadata exchange, from jump/develop, in a new worktree. The four
# files come from runs/nd/pphop/incoming/. The production checkout's files
# are not touched (the repository gains a branch and a worktree).
set -euo pipefail
IN=/root/qwen38fn/runs/nd/pphop/incoming
O=/root/qwen38fn/runs/nd/pphop
W=/root/src/vllm-jump/feat-pp-hop-rows
P=/root/src/vllm-jump/develop-next
BR=jump/feat/pp-hop-rows-hint
[ -e "$W" ] && { echo "exists already: $W" >&2; exit 1; }
[ -z "$(git -C "$P" status --porcelain)" ] || { echo "the production tree is dirty" >&2; exit 1; }
git -C "$P" worktree add "$W" -b "$BR" jump/develop > "$O/worktree.out" 2>&1
for f in vllm/distributed/pp_transport/rows_hint.py vllm/v1/worker/gpu_worker.py \
         vllm/envs.py tests/distributed/test_pp_rows_hint.py; do
  mkdir -p "$W/$(dirname "$f")"
  cp "$IN/$(basename "$f")" "$W/$f"
done
git -C "$W" add -A
git -C "$W" status --short
git -C "$W" commit -q -F "$IN/commit-msg.txt"
echo "branch $BR at $(git -C "$W" rev-parse --short=10 HEAD), on jump/develop $(git -C "$W" rev-parse --short=10 jump/develop)"
git -C "$W" diff --stat jump/develop HEAD | tail -n 6
echo "production tree: $(git -C "$P" status --porcelain | wc -l) changed files, HEAD $(git -C "$P" rev-parse --short=10 HEAD), on $(git -C "$P" branch --show-current)"
