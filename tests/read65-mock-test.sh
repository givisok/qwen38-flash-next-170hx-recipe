#!/bin/bash
# read65-mock-test.sh - runs/diag-65-20261215/read65.sh on a fixture written
# in the formats the window of 2026-12-15 really left behind (second-boot.log
# prefixes every line with a UTC stamp: "2026-12-15T08:38:43Z probe 1 rc=0 in
# 57 s -> <file>"; the status file's first line carries the stamp; the probe
# outputs are the probe scripts' own lines; w62-go.out lives under w62/). The
# reader must print the marks, the phases, every probe line with its output
# in full, the post pass's last line - and `collect` must pack exactly the
# window's files: never a container's log, never a config. A line naming a
# secret is dropped. On any machine (no rig).
# usage: tests/read65-mock-test.sh        Exit status 0 when every check passes.
R=$(dirname "$(dirname "$(readlink -f "$0")")")
RD=$R/runs/diag-65-20261215/read65.sh
T=$(mktemp -d /tmp/read65-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }
count() { [ "$(/usr/bin/grep -cE "$2" "$1" 2>/dev/null)" = "$3" ]; check $? "$4"; }
lacks() { if /usr/bin/grep -qE "$2" "$1" 2>/dev/null; then check 1 "$3"; else check 0 "$3"; fi; }

# ---- the fixture: the window's files as second-boot.sh and the probes wrote them
D=$T/nd/trial-44d1-20261214
J=$T/jump-next
S=20261215T083417Z
mkdir -p "$D/w62" "$D/w46" "$J"
cat > "$D/second-boot.status" <<EOF
second boot $S:  -> /root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml on vllm-jump-test:44d15cc4
2026-12-15T08:34:17Z PHASE stop
2026-12-15T08:34:24Z PHASE second-boot
2026-12-15T08:37:46Z KEPT candidate serving (second boot, jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml); rollback = ./run-qwen38fn-jump.sh
2026-12-15T08:37:46Z PHASE probes
2026-12-15T08:40:54Z PHASE restore
2026-12-15T08:44:17Z RESTORED 200
2026-12-15T08:45:19Z WARM resident=47.68/47.68GiB (100.0%)
2026-12-15T08:45:19Z PHASE references
2026-12-15T08:59:52Z trial over in 25 min
EOF
cat > "$D/second-boot.log" <<EOF
2026-12-15T08:34:17Z phase 1: stop the serving stack
2026-12-15T08:34:19Z serving stack stopped
2026-12-15T08:34:24Z phase 2: the second boot, jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml
2026-12-15T08:37:46Z the candidate serves after 202 s
2026-12-15T08:37:46Z phase 3: 5 probes (a budget of 900 s)
2026-12-15T08:37:46Z   boot log: Traceback 0, ERROR 0; GPU KV cache size: 8,515,558 tokens
2026-12-15T08:38:43Z probe 1 rc=0 in 57 s -> $D/second-probe-1-$S.out
2026-12-15T08:39:36Z probe 2 rc=0 in 53 s -> $D/second-probe-2-$S.out
2026-12-15T08:39:36Z probe 3 rc=0 in 0 s -> $D/second-probe-3-$S.out
2026-12-15T08:39:55Z probe 4 rc=0 in 19 s -> $D/second-probe-4-$S.out
2026-12-15T08:40:54Z probe 5 rc=0 in 59 s -> $D/second-probe-5-$S.out
2026-12-15T08:40:54Z restore: back to the serving stack (6 min in)
2026-12-15T08:44:17Z serving stack back: HTTP 200
2026-12-15T08:45:19Z phase 4: the references on production
2026-12-15T08:59:52Z second boot over in 25 min
EOF
cat > "$D/second-probe-1-$S.out" <<'EOF'
## 2026-12-15T08:37:46Z stack: vllm-jump-test:44d15cc4 started 2026-12-15T08:34:24
== hermes: 462 prompt tokens, 28 greedy tokens in 53.2 s, finish stop | gap: mean 0.0125, max 0.2011; |gap| > 0.01: 3, > 0.05: 2, > 0.2: 1; argmax flips 0
   head: '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>'
   the last 16 prompt positions read by prefill chunks of 1 to 64 tokens (64 readings, 0 not of the size asked) against the full prefill: moved by more than 0.01 in 32, the largest move 8.2724, argmax flips 6
   the chunk sizes that moved a position: [1, 2, 8, 11, 12]
== written /root/qwen38fn/runs/jump-next/dc-trial64-a.json
== done 2026-12-15T08:38:43Z
EOF
cat > "$D/second-probe-3-$S.out" <<'EOF'
## a: dc-prod-shape4-20261215T080325Z-a.json: vllm-jump-test:f8d35134 started 2026-12-15T02:52:23
== hermes: generated 28 / 28; the same greedy path for 28 positions
   decode-mode logprob of the chosen token, a against b: mean 0.0077, max 0.1974; count > 0.01: 2, > 0.05: 1
   pos 2: decoded -0.0041 / -0.2015; forced -0.0004 / -0.0004
   the short-chunk logprob of the actual token, a against b: mean 0.1976, max 2.4983; count > 0.01: 30, > 0.05: 23; argmax disagreements 3
   pos 448 chunk 13: short -9.6252 / -7.1269; full -7.1272 / -7.1272
== ru: generated 150 / 150; the same greedy path for 97 positions
EOF
cat > "$D/second-probe-4-$S.out" <<'EOF'
## 08:39:36 stack: vllm-jump-test:44d15cc4 started 2026-12-15T08:34:24
prompt: 462 tokens; tail '"fahrenheit"}}\n</tool_call><|im_end|>\n'
== raw completions, 200 samples (server default sampling)
   117 x valid JSON body: name='get_weather' args={"city": "Paris", "unit": "celsius"} finish=stop
      e.g. '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>'
   Authorization: Bearer fixture-value-1
## done 08:39:55
EOF
cat > "$D/second-probe-5-$S.out" <<'EOF'
== through the parser, 120 answers
   74 x parsed: get_weather city='Rome' unit='fahrenheit' ncalls=1 content_len=0
   1 x NO CALL: finish=stop content_len=0 content=''
== raw text (tool_choice=none), 120 answers
  120 x finish=stop ''
## done 08:40:54
EOF
for i in 2; do printf '== hermes: 462 prompt tokens, 23 greedy tokens in 50.1 s, finish stop\n   head: Rome\n' > "$D/second-probe-$i-$S.out"; done
echo "2026-12-15T08:59:52Z the draw rc=0" > "$D/w46/post44.log"
echo "2026-12-15T08:59:52Z post done: health 200; steps failed or not run: 0; == ms a step against before|lane 1 +0.0" >> "$D/w46/post44.log"
echo "go: the requests running now 0" > "$D/w62/w62-go.out"
echo "guard on: grace 1800 s" > "$D/w62/w62.log"
cp "$D/second-boot.status" "$D/second-boot-$S.status"
echo "g" > "$D/guard62.log"
echo "l" > "$D/second-$S.launch.out"
echo "j" > "$J/dc-trial64-a.json"
echo "d" > "$J/decode-consistency-trial64-a.out"
echo "h" > "$J/hermes-raw-trial64.out"
echo "DOCKER LOG, never packed" > "$D/second-$S.dockerlog"
echo "API_KEY_VALUE_MUST_NOT_TRAVEL: no" > "$J/stack-p1.yml"
echo "x" > "$D/second-probe-9-$S.out"

# ---- A the reading
D=$D J=$J RUN=$T bash "$RD" > "$T/out.txt" 2>&1; rc=$?
check $rc "A the reader runs on the fixture (rc $rc)"
count "$T/out.txt" '^2026-12-15T08:[0-9:]+Z PHASE ' 5 "A the marks: the five phases of the status file"
has "$T/out.txt" '^2026-12-15T08:37:46Z KEPT candidate serving' "A the marks: the KEPT line"
count "$T/out.txt" '^== (the window.s marks|the phases|the probes|the post pass)' 4 "A four sections: the marks, the phases, the probes, the post pass"
count "$T/out.txt" '^2026-12-15T08:[0-9:]+Z phase [1-4]:' 4 "A the phases: four phase lines of the log"
count "$T/out.txt" 'serves after 202 s|serving stack stopped|serving stack back: HTTP 200|second boot over in 25 min' 4 "A the phases: stopped, serves after, back, over"
count "$T/out.txt" '^-- probe [1-5]: probe [1-5] rc=0 in [0-9]+ s -> ' 5 "A five probe lines, the stamp stripped"
has "$T/out.txt" "^-- probe 1: probe 1 rc=0 in 57 s -> $D/second-probe-1-$S.out" "A probe 1's line names its output file"
has "$T/out.txt" '^   head: .*Paris.*celsius' "A probe 1's output is printed: the answer's head"
has "$T/out.txt" '^   the chunk sizes that moved a position: \[1, 2, 8, 11, 12\]' "A probe 1's chunk sizes"
has "$T/out.txt" '^   pos 448 chunk 13: short -9.6252 / -7.1269; full -7.1272 / -7.1272' "A probe 3's worst chunk line"
has "$T/out.txt" '^   117 x valid JSON body: name=.get_weather. args=\{"city": "Paris", "unit": "celsius"\}' "A probe 4's raw counts"
has "$T/out.txt" "^      e.g. '<tool_call>" "A probe 4's example line"
has "$T/out.txt" "^   74 x parsed: get_weather city='Rome' unit='fahrenheit'" "A probe 5's parser counts"
has "$T/out.txt" "^   1 x NO CALL: finish=stop content_len=0 content=''" "A probe 5's NO CALL line"
has "$T/out.txt" "^  120 x finish=stop ''" "A probe 5's raw-text line (two spaces, as hermes-probe.sh writes it)"
has "$D/second-probe-4-$S.out" 'Bearer fixture-value-1' "A the fixture carries a secret-naming line"
lacks "$T/out.txt" 'fixture-value-1' "A a line naming a secret is dropped from the display"
lacks "$T/out.txt" 'API_KEY_VALUE' "A the secret's name does not travel either"
lacks "$T/out.txt" 'probe 9' "A an output file without a log line is not read as a probe"
has "$T/out.txt" '^2026-12-15T08:59:52Z post done: health 200; steps failed or not run: 0;' "A the post pass's last line"
count "$T/out.txt" 'the draw rc=0' 0 "A only the last line of the post pass"

# ---- B collect
D=$D J=$J RUN=$T bash "$RD" collect > "$T/collect.txt" 2>&1; rc=$?
check $rc "B collect runs (rc $rc)"
has "$T/collect.txt" "^== packed: $D/diag65-data.tgz \\([0-9]+ bytes\\): 16 files" "B the pack: 16 files"
tar -tzf "$D/diag65-data.tgz" | sed "s|^${T#/}/||" | sort > "$T/list.txt"
cat > "$T/want.txt" <<EOF
nd/trial-44d1-20261214/guard62.log
nd/trial-44d1-20261214/second-$S.launch.out
nd/trial-44d1-20261214/second-boot-$S.status
nd/trial-44d1-20261214/second-boot.log
nd/trial-44d1-20261214/second-boot.status
nd/trial-44d1-20261214/second-probe-1-$S.out
nd/trial-44d1-20261214/second-probe-2-$S.out
nd/trial-44d1-20261214/second-probe-3-$S.out
nd/trial-44d1-20261214/second-probe-4-$S.out
nd/trial-44d1-20261214/second-probe-5-$S.out
nd/trial-44d1-20261214/second-probe-9-$S.out
nd/trial-44d1-20261214/w62/w62-go.out
nd/trial-44d1-20261214/w62/w62.log
jump-next/dc-trial64-a.json
jump-next/decode-consistency-trial64-a.out
jump-next/hermes-raw-trial64.out
EOF
[ "$(sort "$T/want.txt")" = "$(cat "$T/list.txt")" ]; check $? "B exactly the window's files are packed: the marks, the logs, the probes, the data - w62-go.out under w62/"
lacks "$T/list.txt" 'dockerlog|\.yml$' "B never a container's log, never a config"
# the pack is a raw copy of the rig's files (the display above is what is
# filtered); a pack is pulled only after the rig's own key scan of it
mkdir "$T/x" && tar -xzf "$D/diag65-data.tgz" -C "$T/x"; check $? "B the pack opens"
[ -f "$T/x${T}/jump-next/dc-trial64-a.json" ] && [ -f "$T/x${T}/nd/trial-44d1-20261214/w62/w62-go.out" ]; check $? "B inside the pack: the data file and w62-go.out"
[ ! -e "$T/x${T}/jump-next/stack-p1.yml" ] && [ ! -e "$T/x${T}/nd/trial-44d1-20261214/second-$S.dockerlog" ]; check $? "B inside the pack: no config, no container log"

# ---- C no window
D=$T/nowhere J=$J RUN=$T bash "$RD" > "$T/none.txt" 2>&1; rc=$?
[ "$rc" = 1 ]; check $? "C without a status file the reader refuses (rc $rc)"
has "$T/none.txt" 'NO WINDOW: .*second-boot.status is missing' "C and says so"

echo "read65-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
