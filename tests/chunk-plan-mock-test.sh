#!/bin/bash
# chunk-plan-mock-test.sh - scripts/chunk_plan_rule.py against the plans that
# were measured: the four examples of the record of 2026-12-06 (a prompt cut
# in several steps), the one-step lengths (cp a multiple of 64 - the script
# used to print a phantom tail after them), and the lengths of the window of
# 2026-12-15, whose readings fell on the two sides of a step exactly as the
# rule says (runs/diag-65-20261215.txt). --share prints the share the record
# gives; --check agrees and disagrees on a two-line fixture. On any machine.
# usage: tests/chunk-plan-mock-test.sh     Exit status 0 when every check passes.
R=$(dirname "$(dirname "$(readlink -f "$0")")")
P=$R/scripts/chunk_plan_rule.py
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
plan_of() { python3 -I "$P" "$1" | sed -E 's/^prompt +([0-9]+): (\[.*\]);.*/\1 \2/'; }
expect() { [ "$(plan_of "$1")" = "$1 $2" ]; check $? "the plan of $1 tokens is $2"; }

# ---- A the examples of the record of 2026-12-06
expect 1200 "[1184, ('graph', 16)]"
expect 2002 "[1728, 272, ('graph', 2)]"
expect 3480 "[3456, 16, ('graph', 8)]"
expect 14843 "[6912, 6912, 1008, ('graph', 11)]"

# ---- B one step: no tail after a prompt the first step covered whole
for n in 65 449 462 464 513 577; do expect "$n" "[$n]"; done

# ---- C the window of 2026-12-15
expect 475 "[464, ('graph', 11)]"      # the salted prompts: 24 readings of the big step equal, the tail's part
expect 490 "[480, ('graph', 10)]"      # the Hermes prompt with its 28 greedy tokens behind it
expect 485 "[480, ('graph', 5)]"       # the same with 23 behind it
expect 465 "[464, ('graph', 1)]"       # a reading of one token after a cut
expect 187 "[176, ('graph', 11)]"
expect 148 "[144, ('graph', 4)]"
expect 146 "[144, ('graph', 2)]"
expect 37 "[32, ('graph', 5)]"
expect 32 "[16, ('graph', 16)]"
expect 75 "[75]"                       # one step cold, a step of 11 warm

# ---- D --share and --check
S=$(python3 -I "$P" --share 1 6912)
echo "$S" | /usr/bin/grep -qE '^1-6912: reproducible [0-9]+ of 6912 = 51\.[0-9] %$'; check $? "D --share 1 6912 gives the record's 51.7 % (got: $S)"
T=$(mktemp -d /tmp/chunk-plan-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
cat > "$T/lp.out" <<'EOF'
probe: prompt 1200 last chunk 16 (sha 882fad510bc0): 3 runs -> 1 IDENTICAL
probe: prompt 1300 last chunk 4 (sha 524cb3f8eaa7): 3 runs -> 3 DISTINCT
probe: a line without a reading
EOF
python3 -I "$P" --check "$T/lp.out" > "$T/check.out" 2>&1; rc=$?
[ "$rc" = 1 ]; check $? "D --check exits 1 on a disagreement (rc $rc)"
/usr/bin/grep -q '^agree 1, mismatch 1$' "$T/check.out"; check $? "D one length agrees, one does not"
/usr/bin/grep -q 'prompt 1300: plan \[1296, (.graph., 4)\], measured DISTINCT' "$T/check.out"; check $? "D the disagreeing length is named with its plan"
sed -i 's/DISTINCT/IDENTICAL/' "$T/lp.out"
python3 -I "$P" --check "$T/lp.out" > "$T/check.out" 2>&1; rc=$?
[ "$rc" = 0 ] && /usr/bin/grep -q '^agree 2, mismatch 0$' "$T/check.out"; check $? "D --check exits 0 when every reading agrees (rc $rc)"

echo "chunk-plan-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
