#!/bin/bash
# build-develop.sh - rebuild jump/develop in the given worktree from jump/base
# as a chain of --no-ff merges of the feature branches, with fail-fast checks:
# an unexpected conflict stops the build, the two expected ones (the imports
# at the top of the Qwen4Exp model module, the env declarations in envs.py)
# are resolved by keeping both sides, and every merged Python file must
# byte-compile and pass ruff before the merge is committed.
#
# usage: jump-build-develop.sh <worktree>   (the worktree of the scratch repo that
#          holds the jump/* branches; see runs/base-jump-prep-20261128.txt)
#
# The merge commits are new objects every time (their timestamps), so the sha
# of jump/develop changes from build to build while its tree does not: compare
# trees (`git rev-parse <ref>^{tree}`), not shas, when telling builds apart.
set -euo pipefail
W=$(realpath "${1:?worktree}")
HERE=$(dirname "$(realpath "$0")")
j() { git -C "$W" "$@"; }
export GIT_EDITOR=true

BRANCHES=(
  block-pool-promotion-guard parser-hardening hermes-json router-fp32
  w4a16-draft-head pp-int8-hop qsa-tiefix fn12-prefill ngram-mtp no-tools
  stand-tests marlin-moe-order qsa-draft-meta hc-small-m-sm80
)

j switch -q -C jump/develop jump/base
for b in "${BRANCHES[@]}"; do
  if j merge --no-ff -q -m "Merge jump/feat/$b into jump/develop" "jump/feat/$b"; then
    echo "merged  $b -> $(j rev-parse --short=10 HEAD)"
  else
    unmerged=$(j status --short | grep -E '^(UU|AA|DU|UD)' | cut -c4- | sort | tr '\n' ' ' || true)
    case "$unmerged" in
      *vllm/models/qwen4_exp/nvidia/model.py*) python3 -I "$HERE/jump-resolve.py" model "$W" ;;
    esac
    case "$unmerged" in
      *vllm/envs.py*) python3 -I "$HERE/jump-resolve.py" both "$W" vllm/envs.py "jump/feat/$b" ;;
    esac
    left=$(j status --short | grep -E '^(UU|AA|DU|UD)' | cut -c4- | sort | tr '\n' ' ' || true)
    case "$unmerged" in
      *vllm/models/qwen4_exp/nvidia/model.py*|*vllm/envs.py*) ;;
      *) echo "unexpected conflict merging $b: $left"; exit 1 ;;
    esac
    j add -u
    left=$(j status --short | grep -E '^(UU|AA|DU|UD)' | cut -c4- | sort | tr '\n' ' ' || true)
    [ -z "$left" ] || { echo "unresolved after the resolvers merging $b: $left"; exit 1; }
    if grep -rl -E '^(<<<<<<<|>>>>>>>)' "$W/vllm" "$W/tests" 2>/dev/null; then echo "markers left"; exit 1; fi
    mapfile -t changed < <(j diff --name-only --diff-filter=AM HEAD -- '*.py')
    for f in "${changed[@]}"; do python3 -I -m py_compile "$W/$f"; done
    "$HERE/jump-lint.sh" "$W" HEAD >/dev/null
    j commit -q --no-edit
    echo "merged  $b -> $(j rev-parse --short=10 HEAD) (conflicts resolved, checked)"
  fi
done
echo "jump/develop: $(j rev-parse --short=10 HEAD) | vs base: $(j diff --stat jump/base HEAD | tail -1)"
