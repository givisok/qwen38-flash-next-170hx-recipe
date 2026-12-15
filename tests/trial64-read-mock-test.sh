#!/bin/bash
# tests/trial64-read-mock-test.sh - trial64-read.sh on a fixture of REAL
# formats: the evidence tree of the trial of 2026-12-14
# (runs/trial-44d1-20261214/data) under the names of the trial of 12-15, .bin
# files written in the layout of deep_logprob.py (count, ids, logprobs, top-1),
# and the two outside commands (docker, curl) stubbed. Needs the rig's
# deep_logprob.py: pass its path in DEEPTOOL (it is not in this repository).
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
R=$HERE/runs/trial-64-20261215/trial64-read.sh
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

echo "trial64-read-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
