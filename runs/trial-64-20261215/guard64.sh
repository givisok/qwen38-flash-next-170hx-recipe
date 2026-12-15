#!/bin/bash
# guard64.sh - the fixed guard of the trial of 2026-12-15: guard44.sh with a
# grace of 1800 s - the kept candidate's window: the storm draws, the four
# probes, bi_probe.
GUARD_GRACE=${GUARD_GRACE:-1800} exec bash /root/qwen38fn/runs/nd/trial-44d1-20261214/guard44.sh
