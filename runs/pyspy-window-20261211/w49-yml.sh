#!/bin/bash
# w49-yml.sh - the candidate's config of offer 49's window: the gated config of
# the next trial plus the profiler-config block (torch profiler, traces to
# /root/prof-w49 inside the container, no Python stacks), as a new file next
# to it. Never overwrites: a second call only prints what is there. The file
# carries the API key like its source: mode 600, never printed, never pulled.
# Prints the new file's name, its sha16 and its key NAMES (top level and one
# level down) - no values.
set -u
S=${S:-/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
T=${T:-/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx-prof.yml}
[ -s "$S" ] || { echo "ABORT: the source $S is missing"; exit 1; }
if [ -e "$T" ]; then
  echo "exists, left as it is: $(basename "$T") sha16 $(sha256sum "$T" | cut -c1-16) mode $(stat -c %a "$T")"
else
  umask 077
  { cat "$S"; printf '\n# offer 49 (2026-12-11): the GPU profile of the candidate through /start_profile\nprofiler-config:\n  profiler: torch\n  torch_profiler_dir: /root/prof-w49\n  torch_profiler_with_stack: false\n'; } > "$T"
  chmod 600 "$T"
  echo "made: $(basename "$T") sha16 $(sha256sum "$T" | cut -c1-16) mode $(stat -c %a "$T") bytes $(wc -c < "$T") (source $(wc -c < "$S"))"
fi
echo "same as its source up to the appended block: $(head -c "$(wc -c < "$S")" "$T" | cmp -s - "$S" && echo yes || echo NO)"
echo "profiler-config blocks: $(grep -cE '^profiler-config:' "$T")"
echo "key names of the appended block: $(sed -n '/^profiler-config:/,$p' "$T" | grep -oE '^[ #]*[A-Za-z_][A-Za-z0-9_.-]*' | tr -s ' #\n' '  ' | cut -c1-200)"
