# conv-arm.sh <tag> - one arm of the #52905 trial inside CT 101: the hc-arm
# steps (marks, 6 x sd_bench 1 4, nd_probe shape, battery, greedy texts,
# needle_1m) and then sd_bench 8, the level the aggregate is read at.
# Marks: /root/qwen38fn/runs/nd/<tag>.status (last line ARM DONE | ARM FAILED
# | SD8 rc=N | CONV ARM DONE)
set -u
TAG=${1:?tag}
R=/root/qwen38fn; S=$R/runs/nd
T0=$(date +%s)
bash $S/hc-arm.sh "$TAG" needle
# shellcheck disable=SC1091
source /root/.qwen38fn_env
( cd "$R/tools" && python3 sd_bench.py 8 ) > "$S/$TAG.sd8.out" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) sd_bench 8 rc=$rc N=8 medians tok/s (code prose structured): $(awk '/N=8:/{printf "%s ", $4}' "$S/$TAG.sd8.out")| $(awk '/N=8:/{printf "agg %s; ", $8}' "$S/$TAG.sd8.out")" >> "$S/$TAG.status"
if grep -qE "rc=[1-9]|ARM FAILED" "$S/$TAG.status"; then echo "$(date -u +%FT%TZ) CONV ARM FAILED" >> "$S/$TAG.status"; else echo "$(date -u +%FT%TZ) CONV ARM DONE in $(( $(date +%s) - T0 )) s" >> "$S/$TAG.status"; fi
