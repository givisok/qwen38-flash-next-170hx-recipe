#!/bin/bash
# endtag-tokens.sh [n] [prompt-tag] - how the model closes a JSON tool-call
# body in its own sampled output: </tool_call> as one special token or spelled
# out. n continuations (default 40) of the hermes-style prompt that
# sw-parser.sh saved as runs/jump-next/hermes-prompt-<prompt-tag>.json (the
# default is the run of 2026-12-05).
source /root/.qwen38fn_env
python3 -I "$(dirname "$0")/endtag-tokens.py" "${1:-40}" "${2:-sw-20261205T140516Z}" 2>&1 | grep -viE 'bearer|api[_-]?key'
