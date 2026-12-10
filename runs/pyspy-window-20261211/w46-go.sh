#!/bin/bash
# w46-go.sh - the word for the window of offer 46, as a detached script: the
# ready mark, then w46.sh go (its own checks, then the guard and
# scripts/second-boot.sh, both detached).
W=/root/qwen38fn/runs/nd/trial-a796-69899/w46
touch "$W/w46-ready"
bash "$W/w46.sh" go > "$W/go.out" 2>&1
