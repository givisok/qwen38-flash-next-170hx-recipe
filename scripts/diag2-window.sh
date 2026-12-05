#!/bin/bash
# diag2-window.sh - the second diagnostic window on the candidate stack: is the
# model's own distribution different on the new base, or only what comes out
# of sampling? The hermes-style prompt of the deep check, tokenized by the
# candidate itself:
#   A. the target's next-token probabilities at the first tokens of the greedy
#      continuation (the point where the call's shape is decided) and 200 raw
#      sampled continuations kept in a file (no parser involved)
#   B. the serving parser's verdict on fixed raw bodies (regex-forced output)
#   C. the hermes-style probe through the chat endpoint, 120 answers
#   D. the deep check's cache section, three times
#   E. only if the target's probability of the canonical shape at the decision
#      point is >= SPECOFF_PNAME (0.80): the same A on the candidate booted
#      WITHOUT speculative decoding (a copy of the yml without the
#      speculative block), to tell the sampler from the spec-decode path.
# Then back to the serving stack, PLE warm. Every way out after the stop
# restores the serving stack, a kill included.
# env: NEW_BASE, NEW_IMAGE, NEW_FORK (required); NEW_LAUNCH, PROD_LAUNCH, YML,
#      YML_NOSPEC (default: configs/jump-1m-fp8-ssmbf16-nospec-diag.yml),
#      BOOT_TIMEOUT, SPECOFF_PNAME (default 0.80)
set -u
RUN=/root/qwen38fn
J=$RUN/runs/jump-next
T=$RUN/tools
P=$J/scripts/probes
NEW_BASE=${NEW_BASE:?}
NEW_IMAGE=${NEW_IMAGE:?}
NEW_FORK=${NEW_FORK:?}
PROD_LAUNCH=${PROD_LAUNCH:-run-qwen38fn-jump.sh}
NEW_LAUNCH=${NEW_LAUNCH:-$PROD_LAUNCH}
case "$NEW_LAUNCH" in /*) NL=$NEW_LAUNCH ;; *) NL=$RUN/$NEW_LAUNCH ;; esac
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}
YML_NOSPEC=${YML_NOSPEC:-$RUN/configs/jump-1m-fp8-ssmbf16-nospec-diag.yml}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
SPECOFF_PNAME=${SPECOFF_PNAME:-0.80}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$J/diag2-$STAMP.log
STATUS=$J/diag2-$STAMP.status
STOPPED=0
RESTORING=0
# shellcheck disable=SC1091
source /root/.qwen38fn_env

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mark() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}

wait_healthy() {
  local end=$(( $(date +%s) + $1 )) dead=0
  while [ "$(date +%s)" -lt "$end" ]; do
    [ "$(code)" = 200 ] && return 0
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) dead=0 ;;
      *) dead=$((dead + 1)); [ "$dead" -ge 6 ] && return 1 ;;
    esac
    sleep 10
  done
  return 1
}

warm() {
  timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once > "$J/diag2-restore-$STAMP.warm.out" 2>&1
  say "PLE warm rc=$?: $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$J/diag2-restore-$STAMP.warm.out" | tail -n 1)"
}

restore() {
  say "restore: back to the serving stack"; mark "PHASE restore"
  docker logs qwen-intel > "$J/diag2-new-$STAMP.dockerlog" 2>&1
  ( cd "$RUN" && bash "$PROD_LAUNCH" ) > "$J/diag2-restore-$STAMP.launch.out" 2>&1 \
    || say "restore launch rc=$?: $(tail -n 3 "$J/diag2-restore-$STAMP.launch.out" | cut -c1-160)"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back: HTTP 200"; mark "RESTORED 200"
    warm
    mark "WARM $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$J/diag2-restore-$STAMP.warm.out" | tail -n 1)"
    return 0
  fi
  say "restore: not healthy after the first launch, a second attempt"
  ( cd "$RUN" && docker rm -f qwen-intel 2>/dev/null; bash "$PROD_LAUNCH" ) \
    > "$J/diag2-restore2-$STAMP.launch.out" 2>&1 || say "second launch rc=$?"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "serving stack back on the second attempt: HTTP 200"; mark "RESTORED 200 (second attempt)"
    warm
  else
    say "DOWN: the serving stack does not come back after two launches"
    mark "DOWN: serving stack not healthy after two launches - needs a hand"
  fi
}

echo "diag2 $STAMP: boot timeout ${BOOT_TIMEOUT}s" > "$STATUS"
: > "$LOG"
on_exit() {
  if [ "$STOPPED" = 1 ] && [ "$RESTORING" = 0 ] && [ "$(health)" != 200 ]; then
    RESTORING=1; say "exit with the serving stack down: restoring"; restore
  fi
}
trap on_exit EXIT
say "preflight"
fail() { say "abort: $*"; mark "ABORT $*"; exit 1; }
[ -f "$YML" ] || fail "missing $YML"
[ -f "$YML_NOSPEC" ] || fail "missing $YML_NOSPEC"
[ -x "$RUN/$PROD_LAUNCH" ] || fail "missing $RUN/$PROD_LAUNCH"
[ -x "$NL" ] || fail "missing candidate launcher $NL"
docker image inspect "$NEW_IMAGE" > /dev/null 2>&1 || fail "image $NEW_IMAGE missing"
for f in hermes-lp.sh hermes-lp.py hermes-path.sh hermes-path.py parser-live.sh parser-live.py hermes-probe.sh hermes-probe.py; do
  [ -f "$P/$f" ] || fail "missing $P/$f"
done
for f in jump-deepcheck.py ple-autowarm.sh; do [ -f "$T/$f" ] || fail "missing $T/$f"; done
[ -z "$(git -C "$NEW_FORK" status --porcelain)" ] || fail "$NEW_FORK is dirty"
git -C "$NEW_FORK" merge-base --is-ancestor "$NEW_BASE" HEAD || fail "$NEW_FORK does not descend from $NEW_BASE"
say "candidate tree: $(git -C "$NEW_FORK" rev-parse --short=10 HEAD) ($(git -C "$NEW_FORK" branch --show-current))"
say "serving stack: image $(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null), $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel 2>/dev/null)"
[ "$(code)" = 200 ] || fail "the serving stack is not serving (no HTTP 200): not touching it"
mark "PREFLIGHT ok"

boot_candidate() {  # $1 = yml, $2 = label
  local yml=$1 label=$2 t0 rc
  say "boot the candidate, $label ($(basename "$NL"), $(basename "$yml"))"; mark "PHASE new-boot $label"
  docker logs qwen-intel > "$J/diag2-$label-before-$STAMP.dockerlog" 2>&1
  ( cd "$RUN" && BASE="$NEW_BASE" IMAGE="$NEW_IMAGE" FORK="$NEW_FORK" CONFIG="$yml" \
    bash "$NL" ) > "$J/diag2-$label-$STAMP.launch.out" 2>&1
  rc=$?
  [ "$rc" = 0 ] || say "launch rc=$rc: $(tail -n 4 "$J/diag2-$label-$STAMP.launch.out" | cut -c1-200)"
  if wait_healthy "$BOOT_TIMEOUT"; then
    say "candidate ($label) serving"; mark "NEW healthy $label"; return 0
  fi
  say "candidate ($label) did not come up in $BOOT_TIMEOUT s"; mark "NEW boot FAILED $label"; return 1
}

probe() {  # $1 = name, rest = the command; its output is kept whole
  local name=$1; shift
  say "probe $name"
  ( "$@" ) > "$J/diag2-$STAMP-$name.out" 2>&1
  say "probe $name rc=$? -> diag2-$STAMP-$name.out"
}
show() { grep -E "$1" "$J/diag2-$STAMP-$2.out" | cut -c1-"${3:-220}" | while read -r l; do say "  $l"; done; }

shape_a() {  # $1 = stack tag for the probe wrappers
  probe "lp-$1" bash "$P/hermes-lp.sh" "$1" "${RAW_N:-200}"
  show '^prompt:|^== |^ +[0-9]+ x |^ +[0-9]+ x ' "lp-$1" 200
  grep -A8 "the 'json, no name' bodies" "$J/diag2-$STAMP-lp-$1.out" | cut -c1-200 | while read -r l; do say "    $l"; done
  probe "path-$1" bash "$P/hermes-path.sh" "$1"
  show '^== |^  pos [0-4] ' "path-$1" 260
}

say "stop the serving stack"; mark "PHASE stop"
docker logs qwen-intel > "$J/diag2-before-$STAMP.dockerlog" 2>&1
docker stop -t 30 qwen-intel; STOPPED=1
sleep 5

boot_candidate "$YML" spec-on || { restore; say "window over: no candidate"; exit 1; }
shape_a cand
probe parser-live bash "$P/parser-live.sh" cand
show '^[a-z]' parser-live 230
probe hermes-chat bash "$P/hermes-probe.sh" "${CHAT_N:-120}" 0
show '^== |^ +[0-9]+ x ' hermes-chat 200
for i in 1 2 3; do
  probe "cache$i" python3 -I "$T/jump-deepcheck.py" "diag2-$i-$STAMP" --skip api,tools,tools_more,notools,messages,ngram,depth
  grep -E "identical #|grown" "$J/diag2-$STAMP-cache$i.out" | cut -c1-150 | while read -r l; do say "  [$i] $l"; done
done

# the decision: the chosen token and its probability at position 3, where
# 'name' opens the canonical body
P3=$(grep -E "^  pos 3 chose" "$J/diag2-$STAMP-path-cand.out" | head -n 1)
TOK=$(sed -E "s/^  pos 3 chose '([^']*)'.*/\1/" <<< "$P3")
PRB=$(grep -oE "p=[0-9.]+" <<< "$P3" | head -n 1 | tr -dc '0-9.')
say "decision point on the candidate: $P3"
if [ "$TOK" = name ] && awk -v p="${PRB:-0}" 'BEGIN{exit !(p >= 0.90)}'; then
  say "the target's distribution explains nothing of the shift: booting the candidate without speculative decoding"
  docker rm -f qwen-intel > /dev/null 2>&1; sleep 5
  boot_candidate "$YML_NOSPEC" spec-off || { restore; say "window over"; exit 1; }
  shape_a candnospec
else
  say "the target's own distribution at the decision point differs from production's (name 0.956): no spec-off boot needed"
fi
mark "PROBES done"

restore
say "window over"
mark "window over"
