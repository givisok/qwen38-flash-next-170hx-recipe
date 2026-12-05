#!/bin/bash
# ptrace.sh [n] - the SSE tool-call deltas of regex-forced tool-call bodies,
# piece by piece with the text delta they come with (where a streamed call's
# arguments are cut). n runs per body (default 2).
source /root/.qwen38fn_env
python3 -I "$(dirname "$0")/ptrace.py" "${1:-2}" 2>&1 | grep -viE 'bearer|api[_-]?key'
