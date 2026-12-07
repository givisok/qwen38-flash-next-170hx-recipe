#!/bin/bash
# Repo copy of the rig's /root/qwen38fn/runs/nd/fix/qref-series.sh (paths inside are the rig's).
# qref-series.sh - the reference evening of 2026-12-07, end to end, detached on CT 101:
#   1. the test of switch-to.sh's dead-engine rule: a boot made to fail (runs/nd/qref-fail.sh),
#      the fallback = arm H
#   2. three arms, each switched with the production launcher as its fallback, then measured
#      with the teacher-forced set and the reference prompt (bit-reproducible for fixed
#      numerics: one run each is enough):
#        H = production with the int8 PP handoff off
#        Y = production without the YaRN override (the checkpoint's own rope)
#        R = a BF16 KV cache (Q in BF16 there) with the handoff off
#   3. back to production, checked (the hop at 1, the production yml, HTTP 200)
#   4. the whole usual set as qref-return from +325 s after the boot, as the earlier arms
#   5. a snapshot and one tarball: /tmp/qref-all.tgz
# Status: runs/nd/qref-series.status (the last line: QREF SERIES DONE | QREF SERIES END ...).
# On any exit before the end: if the rig does not serve production's state, production is
# put back first. The key is read from the environment and used in headers only.
set -u
RUN=/root/qwen38fn; J=$RUN/runs/jump-next; SW=$J/scripts/switch-to.sh
S=$RUN/runs/nd/qref-series.status
PROD_L=run-qwen38fn-jump.sh
PROD_YML=configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
HOP=VLLM_QWEN4EXP_PP_INT8_HOP
DONE=0; STAMP=""; LAST=""; RC=""
# shellcheck disable=SC1091
source /root/.qwen38fn_env
cd "$RUN" || exit 1
PROD_SHA=$(sha256sum "$PROD_YML" | cut -c1-16)
[ -f "$S" ] && mv "$S" "$S.$(date -u +%Y%m%dT%H%M%SZ)"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$S"; }
code() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
metric() { curl -s -m 10 http://127.0.0.1:8080/metrics | grep -E "^$1" | awk '{s+=$NF} END {printf "%d", s}'; }
reqs() { metric 'vllm:request_success_total'; }
running() { metric 'vllm:num_requests_running'; }
ctr() { docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel 2>/dev/null; }
envof() { docker exec qwen-intel printenv "$1" 2>/dev/null; }
cfgsha() { docker exec qwen-intel sha256sum /opt/stack.yml 2>/dev/null | cut -c1-16; }
state() { echo "health $(code), $HOP=$(envof $HOP), config $(cfgsha), $(ctr)"; }
serving_prod() { [ "$(code)" = 200 ] && [ "$(envof $HOP)" = 1 ] && [ "$(cfgsha)" = "$PROD_SHA" ]; }

switch() {  # $1 = the launcher to put on, $2 = its fallback; the marks go to the status; LAST, STAMP, RC
  BOOT_TIMEOUT=480 DEAD_AFTER=2 bash "$SW" "$1" "$2" > /dev/null 2>&1; RC=$?
  local st; st=$(ls -t "$J"/switch-*.status | head -n 1)
  STAMP=$(basename "$st" .status); STAMP=${STAMP#switch-}
  LAST=$(tail -n 1 "$st" | cut -c21-240)
  grep -E 'PREFLIGHT|HTTP 200|died in its start-up|not serving|SWITCHED|FELL BACK|DOWN|ABORT' "$st" \
    | cut -c21-220 | while read -r l; do say "  sw | $l"; done
}

measure() {  # $1 = arm, $2 = the hop it must show, $3 = the config sha it must show
  local a=$1 r0 r1 r2 t0 rc w=0
  if [ "$(envof $HOP)" != "$2" ] || [ "$(cfgsha)" != "$3" ]; then
    say "$a: NOT WHAT IT SHOULD BE ($HOP=$(envof $HOP), config $(cfgsha); expected $2, $3) - not measured"
    return
  fi
  say "$a: serving: $(state)"
  say "$a: boot | $(docker logs qwen-intel 2>&1 | grep -E 'GPU KV cache size|Maximum concurrency' | tail -n 2 | cut -c1-120 | tr '\n' ';')"
  while [ "$(running)" != 0 ] && [ $w -lt 36 ]; do sleep 5; w=$((w + 1)); done
  r0=$(reqs); t0=$(date +%s)
  bash runs/jump/scripts/deep-logprob.sh "qref-$a-lp" 1 > "runs/nd/qref-$a-deep.out" 2>&1; rc=$?
  r1=$(reqs)
  say "$a: the teacher-forced set rc=$rc in $(( $(date +%s) - t0 )) s, requests +$((r1 - r0))"
  grep -E ' rc=' "runs/jump/deep/qref-$a-lp/logprob-summary.txt" 2>/dev/null | cut -c1-90 | while read -r l; do say "  deep |$l"; done
  python3 -I runs/nd/pub/logprob_ref.py "runs/nd/qref-$a.ref.json" > "runs/nd/qref-$a-ref.out" 2>&1; rc=$?
  r2=$(reqs)
  say "$a: the reference prompt rc=$rc, $(tail -n 1 "runs/nd/qref-$a-ref.out" | cut -c1-110), requests +$((r2 - r1))"
  say "$a: tracebacks in the boot's log $(docker logs qwen-intel 2>&1 | grep -c Traceback)"
}

restore() {
  [ "$DONE" = 1 ] && return
  if ! serving_prod; then
    say "EXIT before the end: the rig does not serve production's state ($(state)) - putting production back"
    switch "$PROD_L" "$PROD_L"
    say "EXIT: $LAST; $(state)"
  fi
  say "QREF SERIES END before the end (last mark: $LAST)"
}
trap restore EXIT

say "QREF SERIES START: $(state), requests $(reqs)"
say "files: $(sha256sum runs/nd/qref-fail.sh runs/nd/qref-H.sh runs/nd/qref-Y.sh runs/nd/qref-R.sh configs/qref-yarn-off.yml configs/qref-bf16kv.yml "$SW" | awk '{print substr($1,1,16) "=" $2}' | sed "s#runs/nd/##; s#configs/##; s#runs/jump-next/scripts/##" | tr '\n' ' ')"
serving_prod || { say "ABORT: production is not serving its usual state"; exit 1; }
[ "$(running)" = 0 ] || { say "ABORT: a request is running"; exit 1; }

say "1. the test of the dead-engine rule: a boot made to fail, the fallback = arm H"
switch runs/nd/qref-fail.sh runs/nd/qref-H.sh
case "$LAST" in
  *" FELL BACK to runs/nd/qref-H.sh"*)
    if grep -q 'go: the engine died in its start-up 2 times' "$J/switch-$STAMP.status"; then
      say "1. OK: the rule fired and the fallback is up"
    else
      say "1. NOTE: the fallback is up, but the rule did not fire (the wait ended the old way)"
    fi ;;
  *) say "1. UNEXPECTED: $LAST - stopping"; exit 1 ;;
esac
measure H 0 "$PROD_SHA"

for a in Y R; do
  say "2. arm $a"
  if [ "$a" = Y ]; then h=1; c=9df68af79dbd0b59; else h=0; c=5b66597e9c9998b7; fi
  switch "runs/nd/qref-$a.sh" "$PROD_L"
  case "$LAST" in
    *" SWITCHED to runs/nd/qref-$a.sh"*) measure "$a" "$h" "$c" ;;
    *" FELL BACK to $PROD_L"*)
      say "arm $a did not boot: production is back; the failed boot's log: $J/switch-$STAMP-failed.dockerlog" ;;
    *) say "UNEXPECTED on arm $a: $LAST - stopping"; exit 1 ;;
  esac
done

say "3. back to production"
switch "$PROD_L" "$PROD_L"
case "$LAST" in
  *" SWITCHED to $PROD_L"*) ;;
  *) say "3. PRODUCTION DID NOT COME BACK: $LAST"; exit 1 ;;
esac
serving_prod || { say "3. production serves, but not its usual state: $(state)"; exit 1; }
say "3. production is back: $(state)"

START=$(docker inspect -f '{{.State.StartedAt}}' qwen-intel | cut -c1-19)
WANT=$(( $(date -u -d "$START" +%s) + 325 ))
while [ "$(date +%s)" -lt "$WANT" ]; do sleep 5; done
w=0; while [ "$(running)" != 0 ] && [ $w -lt 120 ]; do sleep 5; w=$((w + 1)); done
setsid nohup bash runs/nd/fix/fullchain.sh qref-return >/dev/null 2>&1 </dev/null &
say "4. the whole usual set launched as qref-return at +$(( $(date +%s) - $(date -u -d "$START" +%s) )) s after the boot"
t0=$(date +%s); l=""
while [ $(( $(date +%s) - t0 )) -lt 5400 ]; do
  l=$(tail -n 1 runs/nd/fullchain.status 2>/dev/null)
  case "$l" in *"FULLCHAIN DONE"*|*"FULLCHAIN STOPPED"*) break ;; esac
  sleep 30
done
case "$l" in *"FULLCHAIN DONE"*) say "4. $l" ;; *) say "4. the usual set did not end in DONE: ${l:0:200}" ;; esac

D=runs/nd/qref; mkdir -p "$D"
for f in runs/nd/logs/fullchain-*.out; do [ -f "$f" ] && cp -p "$f" "$D/return-$(basename "$f")"; done
cp -p runs/nd/logs/fullchain.log "$D/return-fullchain.log" 2>/dev/null
cp -p runs/nd/fullchain.status "$D/return-fullchain.status" 2>/dev/null
cp -p "$S" "$D/" 2>/dev/null
tar czf /tmp/qref-all.tgz runs/jump/deep/qref-* "$D" runs/nd/qref-* runs/nd/speed-ab-qref-return-* \
  runs/ssm-ab/qref-return-nd.json runs/mnbt-ab/qref-return* $J/switch-20261207T*.status \
  $(ls "$J"/switch-*-failed.dockerlog 2>/dev/null) 2>/dev/null
say "5. packed /tmp/qref-all.tgz: $(ls -la /tmp/qref-all.tgz | awk '{print $5}') bytes, $(tar tzf /tmp/qref-all.tgz | wc -l) files"
DONE=1
say "QREF SERIES DONE: $(state), requests $(reqs)"
