#!/bin/bash
# trial5443-read.sh - the readings of the server-down trial of the night of
# 2026-12-16/17 (runs/trial-5443-20261216.txt) by the eight lines of its
# rule, from the files the night's chain, the trial, its kept window and the
# post pass left on the rig. Runs in CT 101 after the night; reads files
# only, changes nothing. Every line goes through the key filter. The verdict
# is read by the rule; this prints.
#   1 suites     the GPU logs newer than the baseline tag: the count line
#   2 boot       the trial's log: healthy in, Traceback, ERROR, the KV pool
#   3, 6 gates and speed: the compare file's tables, sd8, recall, production's
#                step time after the window
#   4 likelihood the candidate's .bin files against the baseline arm's: cmp,
#                sha256, the bands where a file differs, the runs' summaries
#   5 hermes     the parser probe and the raw one: the candidate, production
#   7 greedy     bi_probe on both stacks (alone and beside the load)
# then the kept window's draws, the guard, the post pass and the backstop;
#   the night    the conductor's own lines (the quiet gate, the references,
#                the arm, the chain, the calibration, NIGHT DONE), the hold,
#                the short-step watcher
#   8 the short steps  the three decode-consistency readings by step
#                (scripts/probes/dc-by-step.py): the calibration - production's
#                boot after the restore against its boot before - then the
#                candidate against production, salt a and salt b
# The first seven lines are trial64-read.sh (the trial of 2026-12-15) on the
# same kit, unchanged. Knobs for the mock test
# (tests/trial5443-read-mock-test.sh): RUN, BY (the by-step tool).
set -u
RUN=${RUN:-/root/qwen38fn}
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
DEEP=$RUN/runs/jump/deep
T=$RUN/tools
K5=$RUN/runs/nd/trial-5443-20261216          # this trial's own scripts and the pre-flight's marks
N5=$D/night5443                              # the night's marks, beside the kit's
BY=$J/scripts/probes/dc-by-step.py            # the short steps read by step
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
echo "== the night: the conductor's own lines (night5443.log)"
grep -E 'armed:|the night begins|NIGHT |the quiet gate|the decode-consistency reference|NOTE:|pre44\.sh:|the baseline arm .* is done|does not serve|the guard|the hold|the chain is on|the calibration|the chain is not started|ON file' "$N5/night5443.log" 2>/dev/null | cut -c1-260 | sed 's/^/  /'
[ -f "$N5/night5443.log" ] || echo "  (no $N5/night5443.log)"
echo "== the hold, the short-step watcher, the pre-flight by day"
tail -n 3 "$K5/bench_hold5443.log" 2>/dev/null | cut -c1-200 | sed 's/^/  /'
cat "$D/dc5443.log" 2>/dev/null | cut -c1-220 | sed 's/^/  /'
grep -E 'gates on|gate (config|model) rc=|gates: ' "$K5/gates5443/gates5443.log" 2>/dev/null | cut -c1-240 | sed 's/^/  /'
grep -E 'rc=[0-9]+ :: ' "$D/gpu5443-guard.out" 2>/dev/null | cut -c1-240 | sed 's/^/  /'
echo "== 8 the short steps: three readings by step"
dc_pair() {  # $1 = a name, $2 = a.json, $3 = b.json
  if have "$2" && have "$3" && have "$BY"; then
    python3 -I "$BY" "$2" "$3" | grep -E '^## |^== |IT PARTS|answers:|SHORT|chunks of|WHOLE|OWN TAIL|whole-prompt steps|own tail of|decoded along|BY-STEP' | cut -c1-420 | sed 's/^/  /'
  else
    echo "  (missing: $([ -f "$2" ] || echo "$2") $([ -f "$3" ] || echo "$3") $([ -f "$BY" ] || echo "$BY"))"
  fi
}
echo "-- the calibration: production's boot after the restore against its boot before (salt a)"
dc_pair calibration "$J/dc-prod5443-after-a.json" "$J/dc-prod5443-a.json"
echo "-- the candidate against production, salt a"
dc_pair a "$J/dc-trial5443-a.json" "$J/dc-prod5443-a.json"
echo "-- the candidate against production, salt b"
dc_pair b "$J/dc-trial5443-b.json" "$J/dc-prod5443-b.json"
} 2>&1 | grep -viE 'api[_-]?key|secret|password|bearer'
