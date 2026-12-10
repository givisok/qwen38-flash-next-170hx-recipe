#!/bin/bash
# dts-build.sh - on CT 101: the branch of upstream #72219 (draft temperature
# scaling) cherry-picked onto jump/develop, in a new worktree. The patch is
# runs/nd/dts/incoming/72219.patch, `git format-patch -1 ea1e6f65f2` of the
# upstream commit. The production checkout's files are not touched (the
# repository gains a branch and a worktree).
set -euo pipefail
IN=/root/qwen38fn/runs/nd/dts/incoming
O=/root/qwen38fn/runs/nd/dts
W=/root/src/vllm-jump/feat-draft-temp
P=/root/src/vllm-jump/develop-next
BR=jump/feat/draft-temperature-scale
[ -e "$W" ] && { echo "exists already: $W" >&2; exit 1; }
[ -z "$(git -C "$P" status --porcelain)" ] || { echo "the production tree is dirty" >&2; exit 1; }
[ "$(git -C "$P" rev-parse jump/develop)" = "$(git -C "$P" rev-parse HEAD)" ] \
  || { echo "jump/develop is not what the production checkout has checked out" >&2; exit 1; }
git -C "$P" worktree add "$W" -b "$BR" jump/develop > "$O/worktree.out" 2>&1
# --3way: where the patch no longer applies by context, the base blobs decide.
git -C "$W" apply --3way --index "$IN/72219.patch" > "$O/apply.out" 2>&1 || true
cat "$O/apply.out"
git -C "$W" diff --cached --name-only > "$O/apply.files"
# a conflicted path, or a conflict marker in a touched file
if [ -n "$(git -C "$W" diff --name-only --diff-filter=U)" ] \
   || grep -lE '^(<<<<<<<|>>>>>>>) ' $(sed "s|^|$W/|" "$O/apply.files") 2>/dev/null | grep -q .; then
  echo "the patch did not apply cleanly - left uncommitted in $W" >&2
  exit 1
fi
[ "$(wc -l < "$O/apply.files")" = 21 ] || { echo "expected 21 files, got $(wc -l < "$O/apply.files")" >&2; exit 1; }
git -C "$W" commit -q -F "$IN/commit-msg.txt"
echo "branch $BR at $(git -C "$W" rev-parse --short=10 HEAD), on jump/develop $(git -C "$W" rev-parse --short=10 jump/develop)"
git -C "$W" diff --stat jump/develop HEAD | tail -n 3
echo "overlay files against the base: $(git -C "$W" diff --name-only --diff-filter=AM "$(sed -nE 's/^BASE=\$\{BASE:-([^}]*)\}.*/\1/p' /root/qwen38fn/run-qwen38fn-jump.sh | head -n 1)" HEAD -- vllm | grep -c '\.py$')"
echo "production tree: $(git -C "$P" status --porcelain | wc -l) changed files, HEAD $(git -C "$P" rev-parse --short=10 HEAD), on $(git -C "$P" branch --show-current)"
