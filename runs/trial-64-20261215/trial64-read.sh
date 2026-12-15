#!/bin/bash
# trial64-read.sh - the readings of the server-down trial of 2026-12-15
# (runs/trial-64-20261215.txt) by the seven lines of its rule, from the files
# the trial, its kept window and the post pass left on the rig. Runs in CT 101
# after the post pass; reads files only, changes nothing. Every line goes
# through the key filter. The verdict is read by the rule; this prints.
#   1 suites     the GPU logs newer than the baseline tag: the count line
#   2 boot       the trial's log: healthy in, Traceback, ERROR, the KV pool
#   3, 6 gates and speed: the compare file's tables, sd8, recall, production's
#                step time after the window
#   4 likelihood the candidate's .bin files against the baseline arm's: cmp,
#                sha256, the bands where a file differs, the runs' summaries
#   5 hermes     the parser probe and the raw one: the candidate, production
#   7 greedy     bi_probe on both stacks (alone and beside the load)
# then the kept window's draws, the guard, the post pass and the backstop.
# Knob for a mock test (tests/trial64-read-mock-test.sh): RUN.
set -u
RUN=${RUN:-/root/qwen38fn}
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
DEEP=$RUN/runs/jump/deep
T=$RUN/tools
B=$(cat "$D/baseline.tag" 2>/dev/null)
f=$(ls -t "$J"/trial-new-*.launch.out 2>/dev/null | head -n 1); S=${f##*trial-new-}; S=${S%.launch.out}
N=trial-new-$S
C=$J/trial-compare-$S.txt
L=$J/trial-$S.log
have() { [ -f "$1" ]; }
section() {  # $1 = a file, $2 = the first line's regex, $3 = the next section's: the lines between
  have "$1" || { echo "  (no $1)"; return; }
  awk -v a="$2" -v b="$3" '$0 ~ a {f=1} f && $0 ~ b && !($0 ~ a) {exit} f' "$1" | cut -c1-220 | sed 's/^/  /'
}
since() {  # $1 = a journal appended across runs, $2 = the regex of a run's first line, $3 = the lines wanted:
           # those after the LAST first line of a run
  have "$1" || { echo "  (no $1)"; return; }
  awk -v a="$2" -v b="$3" '$0 ~ a {buf=""} $0 ~ b {buf = buf $0 "\n"} END {printf "%s", buf}' "$1"
}
{
echo "== clock $(TZ=Europe/Moscow date '+%F %T') MSK; health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health 2>/dev/null); the container: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel 2>/dev/null)"
echo "== baseline $B; candidate $N; the compare file: $(have "$C" && wc -l < "$C" || echo missing) lines; the trial log: $(have "$L" && echo present || echo missing)"
echo "== the trial's marks:"
tail -n 24 "$J/trial-$S.status" 2>/dev/null | cut -c1-130 | sed 's/^/  /'
echo "== 1 suites: the GPU logs newer than the baseline tag (the count line; NO COUNT LINE = hung or killed)"
for f in $(ls -t "$J"/gpu-*.log 2>/dev/null); do
  [ "$f" -nt "$D/baseline.tag" ] || continue
  c=$(grep -oE '[0-9]+ (passed|failed|errors?|skipped|warnings?)(, [0-9]+ (passed|failed|errors?|skipped|warnings?))* in [0-9.]+s' "$f" | tail -n 1)
  echo "  $(basename "$f"): ${c:-NO COUNT LINE}"
done
echo "== 2 boot (the trial's log):"
grep -E 'NEW healthy|NEW boot FAILED|candidate did not come up|boot log: [0-9]+ x /(Traceback|ERROR|GPU KV cache size)/|boot log: .*GPU KV cache size' "$L" 2>/dev/null | sed -E 's/^[0-9TZ:-]+ //' | cut -c1-200 | sed 's/^/  /'
echo "== 3 and 6: the compare file: ab_compare"
section "$C" '^#### ab_compare' '^#### turns'
echo "== recall (the table of both arms)"
section "$C" '^#### recall' '^#### sd8'
echo "== sd8"
section "$C" '^#### sd8' '^#### deep check'
echo "== production's step time against N after the window (post44.log, its last line)"
tail -n 1 "$D/w46/post44.log" 2>/dev/null | tr '|' '\n' | cut -c1-200 | sed 's/^/  /'
echo "== 4 likelihood: the candidate against the baseline arm; sha256 first 16; the runs' summaries"
for pair in "ru:ru:ru" "prose:prose:prose" "code run 1:code1:code" "code run 2:code2:code"; do  # name:run:corpus
  IFS=: read -r name c k <<< "$pair"
  a=$DEEP/$B-lp-$c.corpus-$k.bin; b=$DEEP/$N-lp-$c.corpus-$k.bin
  if have "$a" && have "$b"; then
    if cmp -s "$a" "$b"; then r=IDENTICAL; else r=DIFFERS; fi
    echo "  $name: $r  $(sha256sum "$a" | cut -c1-16) -> $(sha256sum "$b" | cut -c1-16)"
    [ "$r" = DIFFERS ] && python3 -I "$T/deep_logprob.py" --compare "$a" "$b" | head -n 30 | cut -c1-170 | sed 's/^/     /'
    for t in "$B-lp-$c" "$N-lp-$c"; do
      have "$DEEP/$t/logprob-summary.txt" && echo "     $t: $(grep -E 'rc=|positions' "$DEEP/$t/logprob-summary.txt" | xargs echo | cut -c1-170)"
    done
  else
    echo "  $name: a file is missing ($a or $b)"
  fi
done
a=$DEEP/$N-lp-code1.corpus-code.bin; b=$DEEP/$N-lp-code2.corpus-code.bin
if have "$a" && have "$b"; then
  if cmp -s "$a" "$b"; then r=IDENTICAL; else r=DIFFERS; fi
  echo "  the candidate's two code runs against each other: $r"
fi
echo "== 5 hermes: the candidate (the kept window), then production (the post pass)"
for f in "$D/trial44/probes/prod-hermes.out" "$D/trial44/probes/prod-hermes-raw.out" "$D/prod-hermes.out" "$D/prod-hermes-raw.out"; do
  echo "-- $f"
  have "$f" && grep -E '^## |^ +[0-9]+ x (parsed|NO CALL|valid JSON)' "$f" | cut -c1-140 | sed 's/^/   /'
done
echo "== 7 greedy: bi_probe on the candidate, then on production"
for f in "$D/trial44/bi-probe.out" "$D/bi-after.out"; do
  echo "-- $f"
  have "$f" && grep -E 'control|of [0-9] identical|^BI-PROBE|NO READING' "$f" | cut -c1-200 | sed 's/^/   /'
done
echo "== the kept window: the draws, the probes (the lines after the last start of a run)"
since "$D/trial49-kept.log" "waiting for the trial's KEPT" 'draw K=[0-9]+ rc=|KEPT candidate|NOT KEPT|timed out|no KEPT' | cut -c1-230 | sed 's/^/  /'
since "$D/probes44.log" 'waiting for the draws of kept44' 'probe .* rc=|bi_probe rc=|probes done|NOT RUN|failed|timed out' | cut -c1-200 | sed 's/^/  /'
echo "== the guard, the post pass, the backstop"
tail -n 3 "$D/guard.log" 2>/dev/null | cut -c1-160 | sed 's/^/  /'
tail -n 2 "$D/postwait44.log" 2>/dev/null | cut -c1-200 | sed 's/^/  /'
tail -n 2 "$D/trial49-deadline.log" 2>/dev/null | cut -c1-160 | sed 's/^/  /'
} 2>&1 | grep -viE 'api[_-]?key|secret|password|bearer'
