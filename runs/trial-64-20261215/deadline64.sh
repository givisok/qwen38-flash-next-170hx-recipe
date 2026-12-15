#!/bin/bash
# deadline64.sh - the backstop of the trial of 2026-12-15: deadline44.sh with
# its deadline at 08:00 MSK (production comes back by the hardened switch if
# the trial has not brought it back by then).
DEADLINE=${DEADLINE:-$(TZ=Europe/Moscow date -d '2026-12-15 08:00:00' +%s)} exec bash /root/qwen38fn/runs/nd/trial-44d1-20261214/deadline44.sh
