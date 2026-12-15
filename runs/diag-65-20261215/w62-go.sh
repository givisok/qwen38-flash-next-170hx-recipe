#!/bin/bash
# w62-go.sh - the word for a window of the night of 2026-12-15, as a detached
# script: the ready mark, then w62.sh go (its own checks, then the guard and
# scripts/second-boot.sh, both detached).
W=/root/qwen38fn/runs/nd/trial-44d1-20261214/w62
mkdir -p "$W"
touch "$W/w62-ready"
bash "$(dirname "$(readlink -f "$0")")/w62.sh" go > "$W/w62-go.out" 2>&1
