#!/bin/bash
# read65.sh - the readings of the diagnostic window of 2026-12-15 (offer 69,
# runs/diag-65-20261215/): the window's marks, its phases, the five probes'
# outputs in full (they are short), the post pass's last line on the
# production that is back - and the evidence packed for the repository
# (collect: the marks, the logs of the window, the probes' outputs and data
# files; never a container's log, never a config). Run on the rig after the
# window: bash read65.sh [collect]
# Knobs: D (the trial directory), J (runs/jump-next). The formats are the
# ones second-boot.sh and the probes wrote on 2026-12-15 (the mock test
# feeds exactly those: tests/read65-mock-test.sh).
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
J=${J:-$RUN/runs/jump-next}
F='api[_-]?key|secret|password|bearer'
ST=$D/second-boot.status
[ -f "$ST" ] || { echo "NO WINDOW: $ST is missing"; exit 1; }
STAMP=$(head -n 1 "$ST" | /usr/bin/grep -oE '[0-9]{8}T[0-9]{6}Z' | head -n 1)
safe() { /usr/bin/grep -viE "$F" | cut -c1-400; }

echo "== the window's marks (second-boot.status, stamp $STAMP)"
safe < "$ST"

echo "== the phases"
/usr/bin/grep -E 'phase|serves after|did not come up|serving stack stopped|restore|serving stack back|PLE warm|second boot over|launch rc|engine died|DOWN' "$D/second-boot.log" 2>/dev/null | safe

echo "== the probes (second-boot.log's probe lines, then each output in full)"
i=0
while IFS= read -r line; do
  i=$((i + 1))
  echo "-- probe $i: ${line#*Z }"
  f=$D/second-probe-$i-$STAMP.out
  if [ -f "$f" ]; then safe < "$f"; else echo "   (no output file $f)"; fi
done < <(/usr/bin/grep -E "probe [0-9]+ rc=" "$D/second-boot.log" 2>/dev/null)

echo "== the post pass on the production that is back"
tail -n 1 "$D/w46/post44.log" 2>/dev/null | safe

if [ "${1:-}" = collect ]; then
  L=$(mktemp)
  for f in "$ST" "$D/second-boot.log" "$D/w62/w62.log" "$D/w62/w62-go.out" \
           "$D"/second-probe-*-"$STAMP".out "$D"/second-boot-*"$STAMP".status "$D"/guard62*.log \
           "$D"/second-*"$STAMP".launch.out "$J"/dc-trial64-*.json "$J"/decode-consistency-trial64-*.out \
           "$J"/hermes-raw-trial64*.out; do
    [ -f "$f" ] && printf '%s\0' "${f#/}" >> "$L"
  done
  O=$D/diag65-data.tgz
  tar --null -czf "$O" -C / -T "$L"
  rm -f "$L"
  echo "== packed: $O ($(stat -c %s "$O") bytes): $(tar -tzf "$O" | wc -l) files"
fi
