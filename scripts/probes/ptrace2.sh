#!/bin/bash
# ptrace2.sh <out.json> [n] - the text chunks the engine hands the serving
# layer for regex-forced bodies (/v1/completions, no parser on that path; the
# chat path gets the same chunks), n runs per body (default 3). The file
# feeds dbg-stream.sh replay.
source /root/.qwen38fn_env
python3 -I "$(dirname "$0")/ptrace2.py" "$1" "${2:-3}" 2>&1 | grep -viE 'bearer|api[_-]?key'
