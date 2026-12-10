#!/bin/bash
# a1-rollout.sh prepare | go | verify | rollback  - offer 26, arm A1
# (draft_sample_method: probabilistic) into the production yml. On CT 101.
# The key lives in the yml: nothing here prints it and nothing leaves the
# rig - the backup keeps the yml's mode, the new yml is compared line by
# line with the old one (one line added) and byte for byte with the trial's
# runs/nd/dts/stack-p1.yml, which served the whole A1 arm.
#   prepare  the backup (<yml>.bak-pre-a1), the new yml beside the old one
#            (<yml>.a1-new) and the fallback launcher (the production one
#            with its CONFIG pointed at the backup). Production untouched.
#   go       the checks, then the new yml in place of the old one. The switch
#            itself is a1-go.sh through ct.sh launch (one switch, detached).
#   verify   what serves: the yml and its sha16, the line, PLE, the nat table.
#   rollback the backup back over the yml; then a1-go.sh again.
set -u
cd /root/qwen38fn || exit 1
# shellcheck disable=SC1091
. /root/.qwen38fn_env
Y=configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
B=$Y.bak-pre-a1
NEW=$Y.a1-new
L=run-qwen38fn-jump.sh
FL=runs/nd/dts/run-qwen38fn-jump.a1-back.sh
WANT_OLD=1e44a8e476a768c8
s16() { sha256sum "$1" | cut -c1-16; }
code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}
load() {
  curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics \
    | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'
}
yml_of() { docker inspect -f '{{range .Mounts}}{{if eq .Destination "/opt/stack.yml"}}{{.Source}}{{end}}{{end}}' qwen-intel 2>/dev/null; }

case "${1:-}" in
prepare)
  [ "$(s16 "$Y")" = "$WANT_OLD" ] || { echo "the prod yml is not the one the trial compared against (sha16 $(s16 "$Y"))"; exit 1; }
  [ -e "$B" ] && { echo "$B exists already - nothing done"; exit 1; }
  cp -p "$Y" "$B"
  { sed -n '1,60p' "$B"; echo '  draft_sample_method: probabilistic'; sed -n '61,$p' "$B"; } > "$NEW"
  chmod 600 "$NEW"
  echo "old against new: $(diff "$B" "$NEW" | grep -E '^[0-9]' | tr '\n' ' ') | lines added $(diff "$B" "$NEW" | grep -c '^>'), removed $(diff "$B" "$NEW" | grep -c '^<')"
  echo "the added line: [$(diff "$B" "$NEW" | grep '^>' | cut -c3-)]"
  [ "$(diff "$B" "$NEW" | grep -c '^[<>]')" = 1 ] || { echo "more than one line differs - nothing done"; exit 1; }
  if cmp -s "$NEW" runs/nd/dts/stack-p1.yml; then
    echo "the new yml is byte-identical to the trial's stack-p1.yml: sha16 $(s16 "$NEW")"
  else
    echo "the new yml is NOT the trial's stack-p1.yml - nothing done"; exit 1
  fi
  sed "s|^CONFIG=\\\${CONFIG:-[^}]*}|CONFIG=\\\${CONFIG:-/root/qwen38fn/$B}  # the a1 rollout's fallback: the yml before a1|" "$L" > "$FL"
  chmod 755 "$FL"
  bash -n "$FL" || exit 1
  echo "the fallback launcher against the production one, the lines that differ:"
  diff "$L" "$FL" | grep -E '^[<>]' | cut -c1-200
  echo "backup: $B ($(stat -c '%a %U:%G %s bytes' "$B")), production untouched: HTTP $(code), yml $(s16 "$Y")"
  ;;
go)
  [ -e "$NEW" ] || { echo "nothing prepared (no $NEW)"; exit 1; }
  [ "$(s16 "$Y")" = "$WANT_OLD" ] || { echo "the prod yml is not the one that was prepared against (sha16 $(s16 "$Y"))"; exit 1; }
  cmp -s "$NEW" runs/nd/dts/stack-p1.yml || { echo "the prepared yml is not the trial's stack-p1.yml"; exit 1; }
  [ -x "$FL" ] && [ -e "$B" ] || { echo "the fallback is not prepared"; exit 1; }
  [ -z "$(ps -eo cmd | grep -E '[s]witch-to\.sh|[d]ts-trial|[u]pstream-prep|[b]ase-trial|[f]ullchain|[b]ase-arm|[s]peed_arm|[c]onv-arm')" ] || { echo "work of ours is running: not now"; exit 1; }
  iptables -t nat -S DOCKER > /dev/null 2>&1 || { echo "no DOCKER chain in the nat table: a switch would leave the rig down"; exit 1; }
  [ "$(yml_of)" = "/root/qwen38fn/$Y" ] || { echo "production is not on its yml ($(yml_of))"; exit 1; }
  for i in 1 2 3; do
    [ "$(load)" = 0 ] || { echo "requests are running: not now"; exit 1; }
    sleep 8
  done
  [ "$(code)" = 200 ] || { echo "production does not answer 200"; exit 1; }
  mv -f "$NEW" "$Y"
  echo "the prod yml is the a1 one now: sha16 $(s16 "$Y"), $(stat -c '%a %U:%G %s bytes' "$Y"); the serving container still runs the old one until the switch"
  ;;
verify)
  y=$(yml_of)
  st=$(ls -t runs/jump-next/switch-*.status 2>/dev/null | head -n 1)
  echo "HTTP $(code) | container $(docker inspect -f '{{.State.Status}} {{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel)"
  echo "yml $y, sha16 $(s16 "$y") | the line in the container's yml: $(docker exec qwen-intel sh -c 'grep -cE "^  draft_sample_method: probabilistic$" /opt/stack.yml' 2>/dev/null) | states.py bound: $(docker inspect -f '{{range .HostConfig.Binds}}{{println .}}{{end}}' qwen-intel | grep -c 'sample/states.py')"
  echo "PLE: $(python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)') | nat DOCKER chain: $(iptables -t nat -S DOCKER > /dev/null 2>&1 && echo present || echo MISSING) | switch processes: $(ps -eo cmd | grep -cE '[s]witch-to\.sh')"
  echo "boot: $(docker logs qwen-intel 2>&1 | grep -E 'GPU KV cache size' | tail -n 1 | cut -c1-160)"
  echo "errors in the log: $(docker logs qwen-intel 2>&1 | grep -cE 'Traceback|Engine core initialization failed|ERROR') | last switch line: $(tail -n 1 "$st" | cut -d' ' -f2- | cut -c1-120)"
  ;;
rollback)
  [ -e "$B" ] || { echo "no backup $B"; exit 1; }
  cp -p "$B" "$Y"
  echo "the prod yml is the one before a1 again: sha16 $(s16 "$Y") - the serving container keeps a1 until the next switch (a1-go.sh)"
  ;;
*)
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
