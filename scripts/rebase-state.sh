#!/bin/bash
# rebase-state.sh - where a history rebuild of the fork stands (base moves).
#
# usage (CT 101):   W=<scratch worktree> bash rebase-state.sh
#
# With a rebase in progress in that worktree: the commit it stopped at, the
# last done and the next todo steps, the unmerged files with their conflict
# hunks, and for each file the todo commits that touch it later (such a file
# cannot simply be taken from the tested tree - see rebase-step.sh). With no
# rebase in progress: HEAD and the working tree's state.
# The rebuild itself, in a scratch worktree on a copy of the line to move:
#   git rebase --rebase-merges --empty=drop --onto <new base branch> <old base>
# (2026-12-05: 100 steps, 7 conflict stops, runs/base-jump-switch-20261205.txt)
set -u
W=${W:?scratch worktree}
g() { git -C "$W" "$@"; }
GD=$(g rev-parse --git-dir)
case "$GD" in /*) ;; *) GD=$W/$GD ;; esac
if [ -d "$GD/rebase-merge" ]; then
  echo "== rebase in progress; stopped at: $(g rebase --show-current-patch 2>/dev/null | sed -n 1p | cut -c1-200)"
  echo "-- last done / next todo:"
  grep -vE '^#|^$' "$GD/rebase-merge/done" 2>/dev/null | tail -n 1 | cut -c1-160
  grep -vE '^#|^$' "$GD/rebase-merge/git-rebase-todo" | head -n 3 | cut -c1-160
  echo "-- unmerged files:"; g diff --name-only --diff-filter=U
  for f in $(g diff --name-only --diff-filter=U); do
    echo "---- conflict hunks in $f:"
    awk '/^<<<<<<< /{p=1} p{printf "%5d: %s\n", NR, $0} /^>>>>>>> /{p=0; print ""}' "$W/$f" | cut -c1-230
    later=$(grep -E '^pick' "$GD/rebase-merge/git-rebase-todo" | awk '{print $2}' | while read -r c; do
      g show --name-only --format= "$c" | grep -qx "$f" && g show -s --format='%h %s' "$c" | cut -c1-80; done | tr '\n' ';')
    echo "     later todo commits touching it: ${later:-none}"
  done
  echo "-- status:"; g status --short | grep -vE '^(M |A |D |R )' | head -n 12
else
  echo "== no rebase in progress; HEAD: $(g log --oneline -n 1 | cut -c1-140)"
  g status --short | head -n 5
fi
