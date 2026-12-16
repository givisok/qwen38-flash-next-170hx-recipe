#!/bin/bash
# dcprobe-mock-test.sh - decode-consistency.py on a stub of the serving API
# (tests/stubs/dc-server.py: the formats the real server answered with on
# 2026-12-15, and what the stub plants - a decoded token 0.5 below its
# teacher-forced logprob, an argmax flip at every position 20 modulo 50, a
# prefill chunk of 5 modulo 16 tokens 1.0 lower, and a second "server" whose
# decoded continuations are 0.2 lower, leave the first one's path at token 5
# and read chunks of 9 modulo 16 tokens 2.0 lower). The probe must report
# exactly that: its readings, its chunk table with every reading of the size
# asked, and its comparison of two files. A copy of the probe that cannot read
# the teacher-forced format must fail. On any machine (no rig, no docker).
# usage: tests/dcprobe-mock-test.sh        Exit status 0 when every check passes.
R=$(dirname "$(dirname "$(readlink -f "$0")")")
P=$R/scripts/probes/decode-consistency.py
T=$(mktemp -d /tmp/dcprobe-mock.XXXXXX)
P1=; P2=
trap 'kill $P1 $P2 2>/dev/null; rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }
lacks() { if /usr/bin/grep -qE "$2" "$1" 2>/dev/null; then check 1 "$3"; else check 0 "$3"; fi; }
count() { [ "$(/usr/bin/grep -cE "$2" "$1" 2>/dev/null)" = "$3" ]; check $? "$4"; }
freeport() { python3 -I -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])"; }
PORT1=$(freeport); PORT2=$(freeport)
python3 -I "$R/tests/stubs/dc-server.py" "$PORT1" & P1=$!
STUB_B=1 python3 -I "$R/tests/stubs/dc-server.py" "$PORT2" & P2=$!
for i in 1 2 3 4 5 6 7 8 9 10; do
  curl -s -m 2 -o /dev/null -X POST "http://127.0.0.1:$PORT1/tokenize" -d '{}' && curl -s -m 2 -o /dev/null -X POST "http://127.0.0.1:$PORT2/tokenize" -d '{}' && break
  sleep 0.3
done
export QWEN38FN_API_KEY=fixture-value-1 DC_SALT=15110001 DC_OUT="$T"
probe() { QWEN38FN_BASE="http://127.0.0.1:$1" python3 -I "$2" "${@:3}"; }

# ---- A the readings on the first server
probe "$PORT1" "$P" a > "$T/a.out" 2>&1; rc=$?
check $rc "A the probe runs to its end on the stub (rc $rc)"
has "$T/a.out" '^== hermes: 462 prompt tokens, 150 greedy tokens' "A the Hermes prompt: 462 tokens from the messages route, 150 decoded"
count "$T/a.out" 'gap: mean 0.0033, max 0.5000; \|gap\| > 0.01: 1, > 0.05: 1, > 0.2: 1; argmax flips 3$' 4 "A every prompt: the planted token 2 (gap 0.5) and three argmax flips"
count "$T/a.out" '^   pos 2: ' 0 "A token 2 is a gap, not a flip: no line for it"
count "$T/a.out" '^   pos 8: decoded top 1008 .* forced top 77 ' 1 "A the Hermes continuation: its flip at token 8 (position 470)"
count "$T/a.out" '^   pos 33: decoded top 1033 .* forced top 77 ' 3 "A the three short prompts: their flip at token 33 (position 70)"
has "$T/a.out" '^   the last 16 prompt positions read by prefill chunks of 1 to 64 tokens \(64 readings, 0 not of the size asked\) against the full prefill: moved by more than 0.01 in 4, the largest move 1.0000, argmax flips 0$' "A the chunk table: 64 readings, every one of the size asked; the planted size 5 modulo 16 found in 4"
has "$T/a.out" '^   the chunk sizes that moved a position: \[5, 21, 37, 53\]$' "A the sizes that moved: 5, 21, 37, 53"
count "$T/a.out" 'the last 16 prompt positions' 1 "A only the prompt of 100 tokens and more has a chunk table"
[ -f "$T/dc-a.json" ]; check $? "A the per-position data is written"
python3 -I - "$T/dc-a.json" > "$T/a.json.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d["prompts"]["hermes"]
print("rows", len(r["rows"]), "chunk", len(r["chunk"]["rows"]), "ofsize", sum(x["chunk"] == x["c"] for x in r["chunk"]["rows"]),
      "base", d["prompts"]["hermes"]["chunk"]["salt_base"], "salts", d["prompts"]["hermes"]["chunk"]["salt_lengths"],
      "nochunk", "chunk" in d["prompts"]["ru"] and d["prompts"]["ru"]["chunk"] is None, "stack", d["stack"])
PY
has "$T/a.json.txt" '^rows 150 chunk 64 ofsize 64 base 15110001 salts \[1\] nochunk True stack (no serving container found|no docker here)$' "A the file: 150 rows, 64 chunk readings all of the asked size, the salt base read from DC_SALT, one salt length"

# ---- B the readings on the second server, and the two against each other
probe "$PORT2" "$P" b > "$T/b.out" 2>&1; rc=$?
check $rc "B the probe runs on the second server (rc $rc)"
has "$T/b.out" 'moved by more than 0.01 in 8, the largest move 2.0000' "B its chunk table: the planted sizes 5 and 9 modulo 16"
has "$T/b.out" '^   the chunk sizes that moved a position: \[5, 9, 21, 25, 37, 41, 53, 57\]$' "B the sizes that moved"
probe "$PORT1" "$P" --compare "$T/dc-a.json" "$T/dc-b.json" > "$T/c.out" 2>&1; rc=$?
check $rc "B the comparison runs (rc $rc)"
count "$T/c.out" 'the same greedy path for 5 positions$' 4 "B the paths part at token 5, on every prompt"
count "$T/c.out" 'decode-mode logprob of the chosen token, a against b: mean 0.2000, max 0.2000; count > 0.01: 5, > 0.05: 5$' 4 "B decoded: the second server 0.2 lower along the common path"
count "$T/c.out" 'prefill-mode \(teacher-forced\), a against b: mean 0.0000, max 0.0000; count > 0.01: 0$' 4 "B teacher-forced: the two servers agree"
has "$T/c.out" '^== hermes: 64 chunk readings of the same position and size on both sides$' "B the chunk tables are compared reading by reading"
has "$T/c.out" '^   the short-chunk logprob of the actual token, a against b: mean 0.1250, max 2.0000; count > 0.01: 4, > 0.05: 4; argmax disagreements 0$' "B the short chunks: the planted size 9 modulo 16 found in 4 readings"
has "$T/c.out" '^   the full-prefill logprob, a against b: mean 0.0000, max 0.0000; count > 0.01: 0$' "B the full prefill: the two servers agree"
count "$T/c.out" '^   pos 456 chunk +(9|25|41|57): short .* / .*; full ' 4 "B the worst readings are listed: position 456 with the sizes 9, 25, 41 and 57"
count "$T/c.out" 'no chunk reading of the same positions on both sides' 3 "B a prompt without a chunk table says so"

# ---- C the knobs and the refusals (other salt bases: the first server has
# cached the salts of run A, and a reading of a cached salt is not of its size)
DC_SALT=15210002 DC_QUICK=1 probe "$PORT1" "$P" quick > "$T/quick.out" 2>&1; rc=$?
check $rc "C DC_QUICK: the probe runs (rc $rc)"
count "$T/quick.out" 'the last 16 prompt positions' 0 "C DC_QUICK: no chunk table"
count "$T/quick.out" 'argmax flips 3$' 4 "C DC_QUICK: the decoded readings are still taken"
DC_SALT=15210003 DC_FAMILIES=1 probe "$PORT1" "$P" one > "$T/one.out" 2>&1; rc=$?
check $rc "C DC_FAMILIES=1: the probe runs (rc $rc)"
has "$T/one.out" '^   the last 16 prompt positions read by prefill chunks of 1 to 16 tokens \(16 readings, 0 not of the size asked\)' "C DC_FAMILIES=1: chunk sizes 1 to 16 only"
lacks "$T/a.out" 'fixture-value-1' "C the key is not printed"
lacks "$T/dc-a.json" 'fixture-value-1' "C the key is not written"
probe "$PORT1" "$P" > "$T/noarg.out" 2>&1; rc=$?
[ "$rc" != 0 ]; check $? "C without a tag the probe refuses (rc $rc)"
has "$T/noarg.out" 'python3 decode-consistency.py <tag>' "C and prints its usage"
probe "$PORT1" "$P" --compare "$T/dc-a.json" > "$T/onefile.out" 2>&1; rc=$?
[ "$rc" != 0 ]; check $? "C a comparison of one file is refused (rc $rc)"
probe "$PORT1" "$P" --compare "$T/dc-a.json" "$T/no-such.json" > "$T/missing.out" 2>&1; rc=$?
[ "$rc" != 0 ]; check $? "C a comparison against a missing file fails (rc $rc)"

# ---- E DC_SALT_ROWS: the four prompts with a salt of their own before the
# chat template (the stub's salts are one token); the chunk table on the plain prompt
DC_SALT=15310004 DC_SALT_ROWS=1 probe "$PORT1" "$P" salted > "$T/salted.out" 2>&1; rc=$?
check $rc "E DC_SALT_ROWS: the probe runs (rc $rc)"
has "$T/salted.out" '^== hermes: 463 prompt tokens, 150 greedy tokens' "E the Hermes prompt with its salt: 463 tokens"
count "$T/salted.out" 'prompt tokens, 150 greedy tokens' 4 "E every prompt is read with its salt"
count "$T/salted.out" 'argmax flips 3$' 4 "E the decoded readings are as without the salt"
has "$T/salted.out" '^   the last 16 prompt positions read by prefill chunks of 1 to 64 tokens \(64 readings, 0 not of the size asked\) against the full prefill: moved by more than 0.01 in 4, the largest move 1.0000' "E the chunk table: on the plain prompt, as without the salt"
python3 -I - "$T/dc-salted.json" > "$T/salted.json.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("salt_len", sorted(set(r["salt_len"] for r in d["prompts"].values())), "hermes", d["prompts"]["hermes"]["prompt_tokens"],
      "ru", d["prompts"]["ru"]["prompt_tokens"], "chunk", len(d["prompts"]["hermes"]["chunk"]["rows"]), "base", d["prompts"]["hermes"]["chunk"]["salt_base"])
PY
has "$T/salted.json.txt" '^salt_len \[1\] hermes 463 ru 38 chunk 64 base 15310004$' "E the file: a salt of one token on every prompt, the chunk table on the plain prompt"
python3 -I - "$T/dc-a.json" > "$T/plain.json.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("salt_len", sorted(set(r["salt_len"] for r in d["prompts"].values())), "hermes", d["prompts"]["hermes"]["prompt_tokens"])
PY
has "$T/plain.json.txt" '^salt_len \[0\] hermes 462$' "E without the knob: no salt, the prompt as before"

# ---- D a copy that cannot read the teacher-forced format must fail
sed 's/    return v\["logprob"\] if isinstance(v, dict) else v/    return v/' "$P" > "$T/broken.py"
/usr/bin/grep -q '    return v$' "$T/broken.py"; check $? "D the broken copy is made (val no longer opens the Logprob object)"
probe "$PORT1" "$T/broken.py" broken > "$T/broken.out" 2>&1; rc=$?
[ "$rc" != 0 ]; check $? "D the broken copy fails on the stub's teacher-forced format (rc $rc)"
has "$T/broken.out" 'TypeError' "D with the error the real format gave on 2026-12-15"

echo "dcprobe-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
