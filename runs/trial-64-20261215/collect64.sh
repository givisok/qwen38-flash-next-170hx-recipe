#!/bin/bash
# collect64.sh - the text evidence of the trial of 2026-12-15 as one
# archive on stdout: the files the trial, its kept window, the post pass and
# the readings of the rule left on the rig - the list of the trial of 12-14
# under tonight's names. No container log, no .bin, no raw JSON of a battery;
# a file that does not exist is skipped and named on stderr.
# Run in CT 101 after the post pass:
#   bash collect64.sh > /root/qwen38fn/runs/nd/trial-44d1-20261214/trial64-data.tgz
# then pull it and unpack under runs/trial-64-20261215/data/ in the recipe
# repository (the rig's paths under it); the key scan runs on it before a commit.
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
J=$RUN/runs/jump-next
K=runs/nd/trial-44d1-20261214
B=$(cat "$D/baseline.tag" 2>/dev/null)
S=$(ls -t "$J"/trial-new-*.launch.out 2>/dev/null | head -n 1); S=${S##*trial-new-}; S=${S%.launch.out}
N=trial-new-$S
LIST="
$K/baseline.tag
$K/pre44.log
$K/before44.log
$K/baseline-driver.out
$K/guard44.out
$K/guard.log
$K/trial44-launch.out
$K/trial44-driver.out
$K/trial49-kept.log
$K/probes44.log
$K/postwait44.log
$K/trial49-deadline.log
$K/after.log
$K/post-logprob.out
$K/post-compare-code1.txt
$K/post-compare-code2.txt
$K/post-compare-prose.txt
$K/post-compare-ru.txt
$K/bi-before.out
$K/bi-after.out
$K/prod-hermes.out
$K/prod-hermes-raw.out
$K/prod-retention.out
$K/prod-interleave.out
$K/trial44/probes/prod-hermes.out
$K/trial44/probes/prod-hermes-raw.out
$K/trial44/probes/prod-retention.out
$K/trial44/probes/prod-interleave.out
$K/trial44/bi-probe.out
$K/w46/post44.log
$K/gpu64-guard.out
runs/jump-next/trial-$S.status
runs/jump-next/trial-$S.log
runs/jump-next/trial-new-$S.launch.out
runs/jump-next/trial-compare-$S.txt
runs/jump-next/trial-gate-config-$S.log
runs/jump-next/trial-gate-model-$S.log
runs/jump-next/$N-recall.out
runs/jump-next/$N-turns.out
runs/jump-next/$N-logprob.out
runs/jump-next/$N-deepcheck.out
runs/jump-next/$N-sd8.out
runs/jump-next/$B-recall.out
runs/jump-next/$B-turns.out
runs/jump-next/$B-logprob.out
runs/jump-next/$B-deepcheck.out
runs/jump-next/$B-sd8.out
runs/jump-next/gpu-streamA-$S.out
runs/jump-next/gpu-streamB-$S.out
runs/jump-next/gpu-streamC-$S.out
runs/jump-next/gpu-fork-hc-small-m-sm80.log
runs/mnbt-ab/$B.log
runs/mnbt-ab/$N.log
"
cd "$RUN" || exit 1
T=$(mktemp); trap 'rm -f "$T"' EXIT
for f in $LIST; do [ -f "$f" ] && echo "$f" || echo "missing: $f" >&2; done > "$T"
for f in "$J"/gpu-*.log; do [ "$f" -nt "$D/baseline.tag" ] && [ "$(basename "$f")" != gpu-fork-hc-small-m-sm80.log ] && echo "${f#$RUN/}" >> "$T"; done
tar -czf - --no-recursion -T "$T"
