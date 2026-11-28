#!/bin/bash
# Progress/summary view of one A/B arm. usage: ab_peek.sh <tag>
TAG=${1:?tag}
LOG=/root/qwen38fn/runs/mnbt-ab/$TAG.log
date -u +"now %T"
ls /root/qwen38fn/runs/mnbt-ab/ | tr '\n' ' '
echo
grep -E '^--- section|^  +[0-9]+ \||\[conc\] N=|^  [48] \||\[cold\]|\[logprob\]|\[contention\]|^== battery|rc=|^== done|wrote|^=== |battery acceptance|wall |needle queries|cold32k|run[0-9]:|byte-identical|found=|secret=|^  N=|^r[0-9] |^ctrl|SUMMARY|median' "$LOG" | cut -c1-210 | tail -${2:-60}
