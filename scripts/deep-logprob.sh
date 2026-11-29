#!/bin/bash
# deep-logprob.sh <tag> [code_runs=1] - teacher-forced logprobs of three texts
# against the live server, run by run (see deep_logprob.py): code (~600k
# tokens, the depth test: a change past some depth shows in its band), English
# prose (~50k) and Russian (~15k). code_runs=2 sends the long text twice, for
# the stack's own run-to-run noise band by band.
# The texts: deep-corpora.py --repo <this repo> --tree <a vLLM tree> --out tools/corpora
# Output: runs/jump/deep/<tag>/logprob-*.{txt,summary}; the .bin/.json of each
# run in runs/jump/deep/<tag>-{ru,prose,codeN}.*; compare:
#   python3 tools/deep_logprob.py --compare deep/<old>-code1.bin deep/<new>-code1.bin
set -u
TAG=${1:?tag}
CODE_RUNS=${2:-1}
T=/root/qwen38fn/tools
C=$T/corpora
D=/root/qwen38fn/runs/jump/deep
O=$D/$TAG
mkdir -p "$O"
# shellcheck disable=SC1091
source /root/.qwen38fn_env
export QWEN38FN_API_KEY

one() {  # $1 = label, $2 = run tag, $3 = corpus, $4 = band
  echo "== $1 $(date -u +%FT%TZ)" >> "$O/logprob-summary.txt"
  local t0=$(date +%s)
  python3 -I "$T/deep_logprob.py" "$2" "$C/$3" --band "$4" --out "$D" > "$O/logprob-$2.txt" 2>&1
  echo "   rc=$? in $(( $(date +%s) - t0 )) s" >> "$O/logprob-summary.txt"
}

one ru "$TAG-ru" corpus-ru.txt 5000
one prose "$TAG-prose" corpus-prose.txt 25000
for i in $(seq 1 "$CODE_RUNS"); do
  one "code$i" "$TAG-code$i" corpus-code.txt 50000
done
echo "== $TAG logprobs done $(date -u +%FT%TZ)" >> "$O/logprob-summary.txt"
cat "$O/logprob-summary.txt"
