#!/bin/bash
# tests/trial5443-read-mock-test.sh - trial5443-read.sh on a fixture of REAL
# formats: the evidence tree of the trial of 2026-12-14
# (runs/trial-44d1-20261214/data) under the names of the night of 12-16/17,
# .bin files written in the layout of deep_logprob.py (count, ids, logprobs,
# top-1), and the two outside commands (docker, curl) stubbed - the fixture
# and the checks of tests/trial64-read-mock-test.sh, which the first seven
# lines of this reader are. The night's own sections are read on the evidence
# of 2026-12-15: the fix tree's two decode-consistency readings and
# production's reference of the same salts (the calibration is a file against
# its copy, salt b a copy with three readings planted), the conductor's log
# in its real lines, the hold's log. Needs the rig's deep_logprob.py: pass
# its path in DEEPTOOL (it is not in this repository).
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
R=$HERE/runs/trial-5443-20261216/trial5443-read.sh
BY=$HERE/scripts/probes/dc-by-step.py
EV=$HERE/runs/diag-65-20261215/data/runs/jump-next
PR=$HERE/runs/trial-64-20261215/data/dc-prod-20261215T080325Z.json
DATA=$HERE/runs/trial-44d1-20261214/data
DEEPTOOL=${DEEPTOOL:-/tmp/t64/deep_logprob.py}
[ -f "$DEEPTOOL" ] || { echo "no deep_logprob.py at $DEEPTOOL (set DEEPTOOL)"; exit 2; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
ok=0; bad=0
ck() {  # $1 = the name, $2 = what was counted, $3 = what must be counted
  if [ "$2" = "$3" ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "FAIL $1: expected $3, got $2"; fi
}
n() { grep -cE "$1"; }

# the fixture
ND=$W/r/runs/nd/trial-44d1-20261214
mkdir -p "$W/bin" "$ND/trial44/probes" "$ND/w46" "$W/r/runs/jump-next" "$W/r/runs/jump/deep" "$W/r/tools"
printf '#!/bin/bash\necho "vllm-jump-test:f8d35134 started 2026-12-14T17:29:07Z restarts 0"\n' > "$W/bin/docker"
printf '#!/bin/bash\necho 200\n' > "$W/bin/curl"
chmod +x "$W/bin/docker" "$W/bin/curl"
cp "$DEEPTOOL" "$W/r/tools/"
touch -d '2026-12-14 15:00:00' "$ND/baseline.tag"   # older than the GPU logs of the fixture
echo nextbase-20261215T003652Z >> "$ND/baseline.tag"
S=20261214T160730Z; B=nextbase-20261215T003652Z; N=trial-new-$S
for f in "trial-new-$S.launch.out" "trial-$S.log" "trial-$S.status" "trial-compare-$S.txt"; do
  ln -s "$DATA/runs/jump-next/$f" "$W/r/runs/jump-next/$f"
done
for f in gpu-fork-hc-small-m-sm80.log gpu-fork-hc-small-m-sm80-adapted-20261214T180627Z.log; do
  cp "$DATA/runs/jump-next/$f" "$W/r/runs/jump-next/$f"
done
# a count line with warnings, as the trial's driver prints them (the first version of the reader
# did not see it and printed NO COUNT LINE for a green log)
printf '%s\n' '............................' '156 passed, 3 skipped, 3 warnings in 102.24s (0:01:42)' > "$W/r/runs/jump-next/gpu-fork-ple-20261215.log"
# a run that hung or was killed leaves no count line: the real log without its last line
grep -vE ' in [0-9.]+s *$' "$DATA/runs/jump-next/gpu-fork-hc-small-m-sm80.log" > "$W/r/runs/jump-next/gpu-hung-20261215.log"
for f in trial49-kept.log guard.log postwait44.log trial49-deadline.log bi-after.out prod-hermes.out prod-hermes-raw.out; do
  ln -s "$DATA/runs/nd/trial-44d1-20261214/$f" "$ND/$f"
done
ln -s "$DATA/runs/nd/trial-44d1-20261214/w46/post44.log" "$ND/w46/post44.log"
for f in prod-hermes.out prod-hermes-raw.out; do ln -s "$DATA/runs/nd/trial-44d1-20261214/trial44/probes/$f" "$ND/trial44/probes/$f"; done
ln -s "$DATA/runs/nd/trial-44d1-20261214/trial44/bi-probe.out" "$ND/trial44/bi-probe.out"
# probes44.log is a journal appended across runs: a copy with the lines of a second run after the
# first - the four probes again, a clean line and a line carrying a token the key filter must drop
cp "$DATA/runs/nd/trial-44d1-20261214/probes44.log" "$ND/probes44.log"
w=Bea; w=${w}rer; tok=planted; tok=$tok$(printf 'x%.0s' $(seq 1 40))
cat >> "$ND/probes44.log" <<EOP
2026-12-15T00:00:00Z waiting for the draws of kept44.sh (the lines of a second run), at most 9000 s
2026-12-15T00:00:01Z probe retention rc=0 in 5 s -> prod-retention.out
2026-12-15T00:00:02Z probe hermes rc=0 in 60 s -> prod-hermes.out
2026-12-15T00:00:03Z probe interleave rc=0 in 80 s -> prod-interleave.out
2026-12-15T00:00:04Z probe hermes-raw rc=0 in 18 s -> prod-hermes-raw.out
2026-12-15T00:00:05Z probe planted-clean rc=0 in 1 s -> clean.out
2026-12-15T00:00:06Z probe planted rc=0 in 1 s -> Authorization: $w $tok
EOP

# the night: the conductor's log in its real lines (and lines of pre44.sh's output, which are not the
# conductor's), the hold's log, the short-step watcher's, the pre-flight's, the GPU guard's line
mkdir -p "$ND/night5443" "$W/r/runs/nd/trial-5443-20261216/gates5443" "$W/r/runs/jump-next/scripts/probes"
w=Bea; w=${w}rer; tok=planted; tok=$tok$(printf 'x%.0s' $(seq 1 40))
cat > "$ND/night5443/night5443.log" <<EON
2026-12-16T10:57:55Z armed: the start 2026-12-16 23:30:00 MSK
2026-12-16T20:30:00Z the night begins: the checks
2026-12-16T20:30:01Z the quiet gate: the server's load 0 in two readings 120 s apart, at most 4800 s
2026-12-16T20:41:23Z the decode-consistency reference a (salt 15110201) on production: rc=0 in 95 s
2026-12-16T20:41:24Z a line of the probe's output that is not the conductor's
2026-12-16T20:43:10Z NOTE: the decode-consistency reference b (salt 15110301) failed on production (rc=1 in 3 s) - the short steps are not read with it
2026-12-16T20:43:11Z pre44.sh: the before pass, then the baseline arm (about 40 min); nothing is stopped
2026-12-16T21:23:20Z the baseline arm nextbase-20261216T202411Z is done (2409 s)
2026-12-16T21:23:40Z the hold is on (/root/qwen38fn/runs/nd/trial-5443-20261216/bench_hold5443.sh): busy for the host's quiet check until this script ends
2026-12-16T21:23:45Z the chain is on: started, pid 4242; the watchers started
2026-12-16T23:12:03Z the calibration reading on the production that is back (salt 15110201): rc=0 in 97 s
2026-12-16T23:12:05Z NIGHT DONE: production serves (health 200, the image vllm-jump-test:f8d35134) 108 min after the chain; the trial's last mark: RESTORED
EON
printf '%s\n' '2026-12-16T21:23:38Z hold on: busy for the host.s quiet check until 2026-12-17 07:30:00 MSK or /x/hold.release' '2026-12-16T23:12:05Z hold off: released' > "$W/r/runs/nd/trial-5443-20261216/bench_hold5443.log"
printf '%s\n' '2026-12-16T22:10:00Z waiting for the done line of probes44.sh (the lines of x after this start), at most 9000 s' '2026-12-16T22:20:00Z the watcher: probes done: health 200' '2026-12-16T22:21:00Z dc a (salt 15110201) rc=0 in 61 s, the data file yes' '2026-12-16T22:22:00Z dc b (salt 15110301) rc=0 in 63 s, the data file yes' '2026-12-16T22:22:01Z dc done: 2 reading(s), 0 failed; health 200' > "$ND/dc5443.log"
printf '%s\n' '2026-12-16T07:32:14Z gates on jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml (sha16 c7b6ac968cb98213), image vllm-jump-test:5443de9e, the tree /root/src/vllm-jump/watch-20261215-fork at 29319c7f57 on jump/watch-20261215, beside vllm-jump-test:f8d35134' '2026-12-16T07:32:59Z gate config rc=0 :: layer types      pass: linear_attention x36, indexed_attention x12' '2026-12-16T07:33:44Z gate model rc=0 :: TARGET MODEL BUILT in 1 s: Qwen4ExpForConditionalGeneration' '2026-12-16T07:33:44Z gates: config rc=0, model rc=0 - passed on sha16 c7b6ac968cb98213, the tree 29319c7f57' > "$W/r/runs/nd/trial-5443-20261216/gates5443/gates5443.log"
printf '%s\n' '2026-12-16T07:37:12Z the test on vllm-jump-test:5443de9e, the tree at 29319c7f57' '2026-12-16T07:38:08Z rc=0 :: cuda True NVIDIA CMP 170HX (8, 0) 3.0 GiB free;the kernel object: JITFunction;28 passed in 27.41s;' '2026-12-16T07:38:08Z log: /root/qwen38fn/runs/jump-next/x.log; health after: 200' > "$ND/gpu5443-guard.out"
# the three readings of the rule's point 8: production's reference and the fix tree of 12-15 (the same salts)
cp "$BY" "$W/r/runs/jump-next/scripts/probes/dc-by-step.py"
cp "$PR" "$W/r/runs/jump-next/dc-prod5443-a.json"
cp "$PR" "$W/r/runs/jump-next/dc-prod5443-after-a.json"
cp "$EV/dc-trial64-a.json" "$W/r/runs/jump-next/dc-trial5443-a.json"
cp "$EV/dc-trial64-b.json" "$W/r/runs/jump-next/dc-trial5443-b.json"
python3 -I - "$EV/dc-trial64-b.json" "$W/r/runs/jump-next/dc-prod5443-b.json" <<'PY2'
import json, sys
d = json.load(open(sys.argv[1]))
rows = d["prompts"]["hermes"]["chunk"]["rows"]
for x in rows[:3]:
    x["short"] -= 0.2            # three readings planted 0.2 apart
rows[0]["short_top"] = 7         # and one disagreement
json.dump(d, open(sys.argv[2], "w"))
PY2
# .bin files in the tool's layout: the candidate equal to the baseline on ru and the two code
# runs, different in three logprobs of the second band of prose and in 250 of its top-1
python3 -I - "$W/r/runs/jump/deep" "$B" "$N" <<'PY'
import array, math, sys
d, b, n = sys.argv[1:4]
def write(name, ids, lps, top1):
    with open(name, "wb") as f:
        array.array("i", [len(ids)]).tofile(f)
        for a in (ids, lps, top1):
            array.array("f" if a is lps else "i", a).tofile(f)
m = 60000   # two bands at the tool's default of 50,000, as the prose corpus on the rig
ids = list(range(1000, 1000 + m))
for c in ("ru", "code1", "code2"):
    lps = [math.nan] + [-1.25 - 0.01 * (i % 7) for i in range(1, m)]
    top1 = ids[:1] + [ids[i] if i % 5 else ids[i] + 1 for i in range(1, m)]
    for tag in (b, n):
        write(f"{d}/{tag}-lp-{c}.corpus-{c if c == 'ru' else 'code'}.bin", ids, lps, top1)
lps = [math.nan] + [-2.0 - 0.02 * (i % 11) for i in range(1, m)]
top1 = ids[:1] + [ids[i] if i % 4 else ids[i] + 1 for i in range(1, m)]
write(f"{d}/{b}-lp-prose.corpus-prose.bin", ids, lps, top1)
l2, t2 = lps[:], top1[:]
l2[52000] -= 0.5; l2[53000] += 0.25; l2[59000] -= 0.75
for i in range(52001, 52500, 2):   # 250 top-1 flips in the second band: 2.5 % of it
    t2[i] = ids[i] + 1
write(f"{d}/{n}-lp-prose.corpus-prose.bin", ids, l2, t2)
PY
for t in "$B-lp-ru" "$N-lp-ru" "$B-lp-prose" "$N-lp-prose" "$B-lp-code1" "$N-lp-code1" "$B-lp-code2" "$N-lp-code2"; do
  mkdir -p "$W/r/runs/jump/deep/$t"; printf 'rc=0\n  prompt_tokens 60000 | positions 60000 | 61.0 s\n' > "$W/r/runs/jump/deep/$t/logprob-summary.txt"
done

O=$(PATH="$W/bin:$PATH" RUN="$W/r" bash "$R" 2>&1)
[ -z "${VERBOSE:-}" ] || echo "$O"

# the header and the names: the candidate from the newest launch.out, the baseline from its tag
ck "the health and the container" "$(printf '%s\n' "$O" | n '^== clock .*health 200; the container: vllm-jump-test:f8d35134 started')" 1
ck "the names of the two arms" "$(printf '%s\n' "$O" | n "^== baseline $B; candidate $N; .* lines; the trial log: present")" 1
ck "the trial's marks" "$(printf '%s\n' "$O" | n '^  2026-12-14T17:03:48Z KEPT candidate serving')" 1
# 1 suites: the count line of each GPU log newer than the tag; a killed run is NO COUNT LINE
ck "suites: 5 failed, 22 passed" "$(printf '%s\n' "$O" | n 'gpu-fork-hc-small-m-sm80\.log: 5 failed, 22 passed in 27\.59s')" 1
ck "suites: 27 passed" "$(printf '%s\n' "$O" | n 'gpu-fork-hc-small-m-sm80-adapted-20261214T180627Z\.log: 27 passed in 26\.77s')" 1
ck "suites: a count line with warnings" "$(printf '%s\n' "$O" | n 'gpu-fork-ple-20261215\.log: 156 passed, 3 skipped, 3 warnings in 102\.24s')" 1
ck "suites: no count line" "$(printf '%s\n' "$O" | n 'gpu-hung-20261215\.log: NO COUNT LINE')" 1
# 2 boot
ck "boot: healthy in 232 s" "$(printf '%s\n' "$O" | n 'NEW healthy in 232 s')" 1
ck "boot: 0 Traceback, 0 ERROR" "$(printf '%s\n' "$O" | n 'boot log: 0 x /(Traceback|ERROR)/')" 2
ck "boot: the KV pool" "$(printf '%s\n' "$O" | n 'GPU KV cache size: 8,278,144 tokens')" 1
# 3 and 6: the sections of the compare file, in order, each once
ck "ab_compare: the ladder and the contention" "$(printf '%s\n' "$O" | n '^  == (LADDER|CONC|COLD prefill|CONTENTION)')" 4
ck "recall: both arms' rows" "$(printf '%s\n' "$O" | n '^   +[0-9] \| +[0-9]+ \| +[0-9]+/ +[0-9]+ \|')" 12
ck "sd8: six aggregates" "$(printf '%s\n' "$O" | n 'N=8: .*aggregate [0-9.]+ tok/s')" 6
ck "sd8: no line of the deep check" "$(printf '%s\n' "$O" | n 'api_nonstream')" 0
ck "production's step time after the window (post44.log, and postwait's copy of the line)" "$(printf '%s\n' "$O" | n '^  2026-12-14T17:42:30Z post done: health 200')" 2
# 4 likelihood
ck "likelihood: ru identical" "$(printf '%s\n' "$O" | n '^  ru: IDENTICAL  [0-9a-f]{16} -> [0-9a-f]{16}$')" 1
ck "likelihood: code run 1 identical" "$(printf '%s\n' "$O" | n '^  code run 1: IDENTICAL')" 1
ck "likelihood: code run 2 identical" "$(printf '%s\n' "$O" | n '^  code run 2: IDENTICAL')" 1
ck "likelihood: prose differs" "$(printf '%s\n' "$O" | n '^  prose: DIFFERS  [0-9a-f]{16} -> [0-9a-f]{16}$')" 1
ck "likelihood: the bands of prose" "$(printf '%s\n' "$O" | n '^     @ *(0|50000)-[0-9]+ +-?[0-9.]+ +-?[0-9.]+ +-?[0-9.-]+ ')" 2
ck "likelihood: the fixture's 250 top-1 flips in the second band" "$(printf '%s\n' "$O" | n '^     @ *50000-60000 .* +2\.5% +75\.0%/ 72\.5%$')" 1
ck "likelihood: the summaries of the eight runs" "$(printf '%s\n' "$O" | n '^     (nextbase|trial-new)-[0-9A-Z]+-lp-[a-z0-9]+: rc=0')" 8
ck "likelihood: nothing missing in the fixture" "$(printf '%s\n' "$O" | n 'a file is missing')" 0
ck "the two code runs of the candidate against each other" "$(printf '%s\n' "$O" | n "^  the candidate.s two code runs against each other: IDENTICAL")" 1
# 5 hermes
ck "hermes: the candidate's parser probe" "$(printf '%s\n' "$O" | n "64 x parsed: get_weather city='Paris' unit='celsius'")" 1
ck "hermes: production's parser probe" "$(printf '%s\n' "$O" | n "84 x parsed: get_weather city='Paris' unit='celsius'")" 1
ck "hermes raw: the JSON lines of both stacks (3 and 5), none of the other-text lines" "$(printf '%s\n' "$O" | n '^   +[0-9]+ x valid JSON body')" 8
# 7 greedy
ck "greedy: alone on both stacks" "$(printf '%s\n' "$O" | n 'control, alone(, after)?: identical=True')" 4
ck "greedy: beside the decoders" "$(printf '%s\n' "$O" | n 'decoders: 0 of 3 identical')" 2
# the kept window, the guard, the post pass, the backstop
ck "the draws" "$(printf '%s\n' "$O" | n 'draw K=[468] rc=0')" 3
ck "the storm's time to first token" "$(printf '%s\n' "$O" | n 'ttft=15\.31 s')" 1
ck "the first run's probe lines are not printed" "$(printf '%s\n' "$O" | n '^  2026-12-14T17:0[5-8]:[0-9]+Z probe (retention|hermes|interleave|hermes-raw) rc=0 in')" 0
ck "the last run's probe lines" "$(printf '%s\n' "$O" | n '^  2026-12-15T00:00:0[0-9]Z probe (planted-clean|retention|hermes|interleave|hermes-raw) rc=0 in')" 5
ck "the guard restored production" "$(printf '%s\n' "$O" | n 'the switch ended rc=0')" 1
ck "the post pass's last line" "$(printf '%s\n' "$O" | n 'POSTWAIT DONE: post44\.sh rc=0; health 200')" 1
# the filter: a planted token is not printed; the line before it is
ck "the planted token is not printed" "$(printf '%s\n' "$O" | n 'plantedx')" 0
ck "the clean line before it is printed" "$(printf '%s\n' "$O" | n 'probe planted-clean rc=0 in 1 s')" 1

# the night: the conductor's own lines only, the hold, the watcher, the pre-flight
ck "the night: the conductor's lines" "$(printf '%s\n' "$O" | n '^  2026-12-16T(10:57:55|20:30:00|20:30:01|20:41:23|20:43:10|20:43:11|21:23:20|21:23:40|21:23:45|23:12:03)Z ')" 10
ck "the night: not a line of another's output" "$(printf '%s\n' "$O" | n 'a line of the probe.s output that is not the conductor')" 0
ck "the night: the quiet gate, the references, the NOTE" "$(printf '%s\n' "$O" | n '^  2026-12-16T20:(30:01|41:23|43:10)Z (the quiet gate|the decode-consistency reference a|NOTE: the decode-consistency reference b)')" 3
ck "the night: the arm, the hold, the chain, NIGHT DONE" "$(printf '%s\n' "$O" | n 'the baseline arm nextbase-20261216T202411Z is done \(2409 s\)|the hold is on|the chain is on: started, pid 4242|NIGHT DONE: production serves .* 108 min after the chain')" 4
ck "the hold's lines" "$(printf '%s\n' "$O" | n '^  2026-12-16T(21:23:38|23:12:05)Z hold (on|off): (busy for the host.s quiet check until 2026-12-17 07:30:00 MSK|released)')" 2
ck "the watcher's lines" "$(printf '%s\n' "$O" | n '^  2026-12-16T22:(20|21|22):[0-9]+Z (the watcher: probes done|dc [ab] \(salt 15110[23]01\) rc=0|dc done: 2 reading\(s\), 0 failed; health 200)')" 4
ck "the pre-flight's gates" "$(printf '%s\n' "$O" | n '^  2026-12-16T07:3[23]:[0-9]+Z (gate (config|model) rc=0|gates: config rc=0, model rc=0 - passed on sha16 c7b6ac968cb98213, the tree 29319c7f57|gates on jump-1m)')" 4
ck "the GPU guard's count line" "$(printf '%s\n' "$O" | n '^  2026-12-16T07:38:08Z rc=0 :: .*28 passed in 27\.41s;')" 1
ck "the GPU guard's log line is not printed" "$(printf '%s\n' "$O" | n 'log: /root/qwen38fn/runs/jump-next/x.log; health after')" 0
# 8 the short steps
ck "the three pairs are named" "$(printf '%s\n' "$O" | n '^-- (the calibration: production.s boot after the restore against its boot before \(salt a\)|the candidate against production, salt [ab])$')" 3
ck "the chunk readings named with their salt base: twice 15110001, once 15110101" "$(printf '%s\n' "$O" | n '^  == hermes: 64 chunk readings of the same position and size on both sides \(salt base 1511000[1]\)')" 2
ck "salt b's base" "$(printf '%s\n' "$O" | n '^  == hermes: 64 chunk readings of the same position and size on both sides \(salt base 15110101\)')" 1
ck "the calibration: the short chunks all equal" "$(printf '%s\n' "$O" | n '^     SHORT prefill steps .* above 0.01: 0 of 64, above 0.05: 0; the largest 0.0000; argmax disagreements 0$')" 1
ck "whole-prompt steps equal: in all three pairs (the fix tree's are production's)" "$(printf '%s\n' "$O" | n '^        WHOLE-prompt steps, the full reading a against b: 24 of 24 equal within 0.0001; the largest 0.0000$')" 3
ck "the salted tail equal: in the calibration and in salt b, not in salt a" "$(printf '%s\n' "$O" | n '^        the prompt.s OWN TAIL of 11 tokens, the full reading a against b: above 0.01: 0 of 40, above 0.05: 0; the largest 0.0000; argmax disagreements 0$')" 2
ck "no path parts in the calibration and in salt b; three in salt a (production's reference of 12-15 was warm)" "$(printf '%s\n' "$O" | n 'IT PARTS HERE')" 3
ck "the calibration's BY-STEP: all zero" "$(printf '%s\n' "$O" | n '^  BY-STEP: .*short 0/64 above 0.01 max 0.0000 disagreements 0 \| full whole 0/24 above 0.0001 max 0.0000 \| full tail 0/40 above 0.01 max 0.0000 disagreements 0')" 1
ck "salt a: the record's numbers of 12-15" "$(printf '%s\n' "$O" | n '^     SHORT prefill steps .* above 0.01: 30 of 64, above 0.05: 23; the largest 2.4983 at prompt position 448, chunk 13; argmax disagreements 3$')" 1
ck "salt a: the salted tail" "$(printf '%s\n' "$O" | n '^        the prompt.s OWN TAIL of 11 tokens, the full reading a against b: above 0.01: 12 of 40, above 0.05: 8; the largest 8.0462; argmax disagreements 1$')" 1
ck "salt a: the BY-STEP line" "$(printf '%s\n' "$O" | n '^  BY-STEP: .*short 30/64 above 0.01 max 2.4983 disagreements 3 \| full whole 0/24 above 0.0001 max 0.0000 \| full tail 12/40 above 0.01 max 8.0462 disagreements 1')" 1
ck "salt b: the three planted readings and the one disagreement" "$(printf '%s\n' "$O" | n '^     SHORT prefill steps .* above 0.01: 3 of 64, above 0.05: 3; the largest 0.2000 at prompt position 448, chunk 13; argmax disagreements 1$')" 1
ck "three BY-STEP lines" "$(printf '%s\n' "$O" | n '^  BY-STEP: ')" 3
ck "the tool's own header lines: a and b of every pair" "$(printf '%s\n' "$O" | n '^  ## [ab]: .*dc-(prod|trial)5443-(after-a|[ab])\.json: vllm-jump-test:(f8d35134|44d15cc4) started')" 6
ck "the size classes are printed for each pair" "$(printf '%s\n' "$O" | n '^        chunks of ( 1 to 16|17 to 32|33 to 48|49 to 64) tokens: ')" 12
# the filter again: a planted token in the night's log is not printed
printf '%s\n' "2026-12-16T23:59:00Z NOTE: Authorization: $w $tok" >> "$ND/night5443/night5443.log"
O2=$(PATH="$W/bin:$PATH" RUN="$W/r" bash "$R" 2>&1)
ck "a planted token in the night's log is not printed" "$(printf '%s\n' "$O2" | n 'plantedx')" 0
ck "and the lines before it still are" "$(printf '%s\n' "$O2" | n 'NIGHT DONE: production serves')" 1

echo "trial5443-read-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
