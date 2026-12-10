#!/bin/bash
# w46-before.sh - the before pass of offer 46 as a detached script
# (scripts/ct.sh launch takes no argument): w46.sh before - its own checks,
# then the lane pass and the draws on the production that serves.
W=/root/qwen38fn/runs/nd/trial-a796-69899/w46
bash "$W/w46.sh" before >> "$W/before-driver.out" 2>&1
