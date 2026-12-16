#!/bin/bash
# guard5443.sh - the guard of the trial of 2026-12-17: the kit's guard44.sh
# (the fixed guard by path and sha16) with a grace of 1800 s - the kept
# candidate's window: the storm draws, the four probes, bi_probe and the two
# decode-consistency readings (dc5443.sh). The trial of 2026-12-15 ran this
# window with 1800 s for all of these and a bounded hold; a longer one would
# bring the chain's end closer to the host's window of 04:00.
GUARD_GRACE=${GUARD_GRACE:-1800} exec bash /root/qwen38fn/runs/nd/trial-44d1-20261214/guard44.sh
