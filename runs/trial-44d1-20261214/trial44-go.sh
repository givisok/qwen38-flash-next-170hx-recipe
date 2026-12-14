#!/bin/bash
# trial44-go.sh - the driver launcher with the candidate tree's commit in its environment
# (scripts/ct.sh launch takes no argument). Order: guard44.sh, this one, kept44.sh, probes44.sh, postwait44.sh, deadline44.sh.
D=/root/qwen38fn/runs/nd/trial-44d1-20261214
HEAD=5b7ad70648 exec bash "$D/trial44.sh"
