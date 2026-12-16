#!/bin/bash
# deadline5443.sh - the backstop of the trial of 2026-12-17: the kit's
# deadline44.sh with its deadline at 03:20 MSK (production comes back by the
# hardened switch if the trial has not brought it back by then; the host
# updates itself from 04:00).
DEADLINE=${DEADLINE:-$(TZ=Europe/Moscow date -d '2026-12-17 03:20:00' +%s)} exec bash /root/qwen38fn/runs/nd/trial-44d1-20261214/deadline44.sh
