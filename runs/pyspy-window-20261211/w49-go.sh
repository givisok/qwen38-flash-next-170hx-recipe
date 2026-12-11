#!/bin/bash
# w49-go.sh - the word for a window of offer 49, as a detached script: the
# ready mark, then w49.sh go (its own checks, then the guard and
# scripts/second-boot.sh, both detached).
W=/root/qwen38fn/runs/nd/trial-a796-69899/w46
touch "$W/w49-ready"
bash "$W/w49.sh" go > "$W/w49-go.out" 2>&1
