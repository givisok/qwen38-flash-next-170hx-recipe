#!/bin/bash
# dc-by-step-mock-test.sh - scripts/probes/dc-by-step.py on the evidence of
# 2026-12-15, as the fixture: the fix tree's reading against production's
# reference (the numbers the record of that day stands on - the short chunks
# 30 of 64 above 0.01, 23 above 0.05, the largest 2.4983, three
# disagreements; the salted prompt's own tail 12 of 40, the largest 8.0462,
# one; the whole-prompt steps equal), the same file against itself (nothing
# above the bound), two readings of different salts (no chunk reading), and
# the usage. On any machine, a second.
#   usage: tests/dc-by-step-mock-test.sh
R=$(dirname "$(dirname "$(readlink -f "$0")")")
P=$R/scripts/probes/dc-by-step.py
A=$R/runs/diag-65-20261215/data/runs/jump-next/dc-trial64-a.json      # the fix tree, cold, salt base 15110001
B=$R/runs/trial-64-20261215/data/dc-prod-20261215T080325Z.json         # production's reference of that morning, the same salts
C=$R/runs/diag-65-20261215/data/runs/jump-next/dc-trial64-b.json      # the fix tree again, salt base 15110101
T=$(mktemp -d /tmp/dc-by-step-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }
count() { [ "$(/usr/bin/grep -cE "$2" "$1" 2>/dev/null)" = "$3" ]; check $? "$4"; }

python3 -I "$P" "$A" "$B" > "$T/ab.out" 2>&1; rc=$?
check $rc "the tool runs on the evidence (rc $rc)"
has "$T/ab.out" "^## a: .*/dc-trial64-a.json: vllm-jump-test:44d15cc4 started 2026-12-15T08:34:24, read 2026-12-15T08:37:46Z" "a named: the fix tree's boot"
has "$T/ab.out" "^## b: .*/dc-prod-20261215T080325Z.json: vllm-jump-test:f8d35134 started 2026-12-15T02:52:23, read 2026-12-15T08:03:25Z" "b named: production's boot"
echo "-- the rows of the Hermes prompt (462 + 28 = 490 = [480 | 10])"
has "$T/ab.out" '^== hermes: 462 prompt tokens; generated 28 / 28, the same greedy path for 28 positions$' "the same greedy path for all 28 positions"
has "$T/ab.out" '^   teacher-forced, a against b, the whole-prompt steps: 19 of 19 equal within 0.0001; above 0.01: 0; the largest 0.0000$' "19 of 19 in the whole-prompt steps equal"
has "$T/ab.out" "^   teacher-forced, a against b, the prompt's own tail of 10 tokens \\(\\[480 \\| 10\\]\\): 7 of 9 equal within 0.0001; above 0.01: 0; the largest 0.0046$" "the 10-token tail: 7 of 9 equal, none above 0.01"
has "$T/ab.out" '^   decoded along the common path, a against b \(written down\): 28 positions; above 0.01: 2, above 0.05: 1; the largest 0.1974; argmax disagreements 0$' "the decoded rows: written down, the largest 0.1974"
echo "-- the chunk table (the salted prompt of 475 = [464 | 11])"
has "$T/ab.out" '^== hermes: 64 chunk readings of the same position and size on both sides \(salt base 15110001\)$' "64 readings of the same position and size"
has "$T/ab.out" '^   SHORT prefill steps \(a chunk of c tokens after a cached prefix\): above 0.01: 30 of 64, above 0.05: 23; the largest 2.4983 at prompt position 448, chunk 13; argmax disagreements 3$' "the short chunks: 30 of 64, 23 above 0.05, the largest 2.4983, three disagreements"
has "$T/ab.out" '^      chunks of  1 to 16 tokens: 6 of 16 above 0.01, 3 above 0.05; the largest 2.4983; disagreements 0$' "chunks of 1 to 16"
has "$T/ab.out" '^      chunks of 17 to 32 tokens: 9 of 16 above 0.01, 8 above 0.05; the largest 2.1638; disagreements 1$' "chunks of 17 to 32"
has "$T/ab.out" '^      chunks of 33 to 48 tokens: 7 of 16 above 0.01, 5 above 0.05; the largest 0.8508; disagreements 1$' "chunks of 33 to 48"
has "$T/ab.out" '^      chunks of 49 to 64 tokens: 8 of 16 above 0.01, 7 above 0.05; the largest 2.2478; disagreements 1$' "chunks of 49 to 64"
has "$T/ab.out" '^   the salted prompt of 475 tokens \(a salt of 13\) = \[464 \| 11\]:$' "the salted prompt named with its plan"
has "$T/ab.out" '^      WHOLE-prompt steps, the full reading a against b: 24 of 24 equal within 0.0001; the largest 0.0000$' "24 of 24 in the whole-prompt steps equal"
has "$T/ab.out" "^      the prompt's OWN TAIL of 11 tokens, the full reading a against b: above 0.01: 12 of 40, above 0.05: 8; the largest 8.0462; argmax disagreements 1$" "the salted prompt's own tail: 12 of 40, the largest 8.0462, one disagreement"
echo "-- the plain prompts (production's reference was a warm run: the paths part)"
has "$T/ab.out" '^== ru: 37 prompt tokens; generated 150 / 150, the same greedy path for 97 positions - IT PARTS HERE$' "ru parts at 97"
count "$T/ab.out" ' - IT PARTS HERE$' 3 "three of the four paths part (the Hermes one does not)"
count "$T/ab.out" '^   a answers: ' 3 "the two answers printed where a path parts"
count "$T/ab.out" '^== hermes: 64 chunk readings' 1 "only the Hermes prompt has a chunk table"
has "$T/ab.out" 'BY-STEP: rows whole 0/19 above 0.0001 max 0.0000 \| rows tail 2/9 above 0.0001 max 0.0046 \| decoded 2/28 above 0.01 max 0.1974 flips 0 \|\| short 30/64 above 0.01 max 2.4983 disagreements 3 \| full whole 0/24 above 0.0001 max 0.0000 \| full tail 12/40 above 0.01 max 8.0462 disagreements 1 \|\|' "the BY-STEP line for the reader"
has "$T/ab.out" ' \|\| rows whole 58/92 above 0.0001 max 0.3868 \| rows tail 4/5 above 0.0001 max 0.0220 \| decoded 20/97 above 0.01 max 0.2001 flips 0 \|\|' "ru in the BY-STEP line"
count "$T/ab.out" '^BY-STEP: ' 1 "one BY-STEP line"

python3 -I "$P" "$A" "$A" > "$T/aa.out" 2>&1; rc=$?
check $rc "the tool runs on one file against itself (rc $rc)"
count "$T/aa.out" ' - IT PARTS HERE' 0 "against itself: no path parts"
has "$T/aa.out" '^   SHORT prefill steps .* above 0.01: 0 of 64, above 0.05: 0; the largest 0.0000; argmax disagreements 0$' "against itself: no chunk reading above the bound"
has "$T/aa.out" '^      WHOLE-prompt steps, the full reading a against b: 24 of 24 equal within 0.0001; the largest 0.0000$' "against itself: the whole-prompt steps equal"
has "$T/aa.out" "^      the prompt's OWN TAIL of 11 tokens, the full reading a against b: above 0.01: 0 of 40, above 0.05: 0; the largest 0.0000; argmax disagreements 0$" "against itself: the tail equal"
count "$T/aa.out" 'decoded along the common path, a against b \(written down\): [0-9]+ positions; above 0.01: 0, above 0.05: 0; the largest 0.0000; argmax disagreements 0$' 4 "against itself: the decoded rows equal on every prompt"
has "$T/aa.out" 'BY-STEP: .*decoded 0/28 above 0.01 max 0.0000 flips 0 \|\| short 0/64 above 0.01 max 0.0000 disagreements 0 \| full whole 0/24 above 0.0001 max 0.0000 \| full tail 0/40 above 0.01 max 0.0000 disagreements 0' "against itself: the BY-STEP line all zero"

python3 -I "$P" "$A" "$C" > "$T/ac.out" 2>&1; rc=$?
check $rc "the tool runs on readings of different salts (rc $rc)"
has "$T/ac.out" '^== hermes: the chunk readings are of different prompts \(salt bases 15110001 and 15110101\) - no reading$' "different salt bases: no chunk reading"
count "$T/ac.out" 'BY-STEP: .*chunks: different salt bases - no reading' 1 "said in the BY-STEP line"
count "$T/ac.out" 'SHORT prefill steps' 0 "no short-chunk line"
has "$T/ac.out" '^== en: 32 prompt tokens; generated 114 / 114, the same greedy path for 114 positions$' "the plain prompts are still read"

python3 -I "$P" "$A" > "$T/one.out" 2>&1; rc=$?
[ "$rc" != 0 ]; check $? "one file: the usage, a non-zero exit (rc $rc)"
has "$T/one.out" 'dc-by-step.py <a.json> <b.json>' "the usage names both files"
python3 -I "$P" "$A" "$T/no-such.json" > "$T/missing.out" 2>&1; rc=$?
[ "$rc" != 0 ]; check $? "a missing file fails (rc $rc)"

echo "dc-by-step-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
