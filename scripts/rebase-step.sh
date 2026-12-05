#!/bin/bash
# rebase-step.sh - resolve the stopped rebase's unmerged files and go on.
#
# usage (CT 101):
#   W=<scratch worktree> REF=<tested one-shot commit> BASEBR=<base branch> \
#     bash rebase-step.sh <file>=<ref|base|done> [...]
#
#   ref   the file as in the tested one-shot commit (the tree the suites and
#         the trial ran on) - right when no later todo commit touches it
#         (rebase-state.sh says which do); the gate of the whole rebuild is
#         `git diff REF HEAD` coming out empty
#   base  upstream's file of the base branch (a fork change upstream carries
#         now, byte-identical)
#   done  resolved by hand before this call
# Then `git rebase --continue` and the state again.
set -u
W=${W:?scratch worktree}
REF=${REF:?tested one-shot commit}
BASEBR=${BASEBR:?base branch}
g() { git -C "$W" "$@"; }
[ $# -gt 0 ] || { echo "usage: ... rebase-step.sh <file>=<ref|base|done> [...]" >&2; exit 2; }
for pair in "$@"; do
  f=${pair%%=*}; m=${pair##*=}
  case $m in
    ref) g checkout "$REF" -- "$f" ;;
    base) g checkout "$BASEBR" -- "$f" ;;
    done) ;;  # resolved by hand before this call
    *) echo "unknown mode $m for $f"; exit 2 ;;
  esac
  [ -z "$(grep -nE '^(<<<<<<< |>>>>>>> )' "$W/$f")" ] || { echo "markers left in $f"; exit 1; }
  g add -- "$f"
  echo "resolved $f from $m"
done
[ -z "$(g diff --name-only --diff-filter=U)" ] || { echo "still unmerged:"; g diff --name-only --diff-filter=U; exit 1; }
g -c core.editor=true rebase --continue > /tmp/rebase-step.out 2>&1; echo "rebase rc=$?"
tail -n 3 /tmp/rebase-step.out | cut -c1-200
W=$W bash "$(dirname "$0")/rebase-state.sh"
