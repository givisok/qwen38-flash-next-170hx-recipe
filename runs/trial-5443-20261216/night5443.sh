#!/bin/bash
# night5443.sh [check|go] - the night's chain of the server-down trial of
# 2026-12-17: the candidate 5443de9e (the nightly of 2026-12-15) + the hand
# port of the fork (the jump/watch-20261215 worktree of the upstream watch at
# 29319c7f57, the image vllm-jump-test:5443de9e, the gated config
# a1-rnull-idx), on the kit of 2026-12-14 as it ran.
#   check   the preconditions and the plan, nothing else (on any state; the
#           ON file of a guard that ended by itself is set aside)
#   go      (the default) started detached hours before (scripts/ct.sh
#           launch): sleeps to START (23:30 MSK of 2026-12-16), then, in order:
#           0 the checks of check;
#           1 the quiet gate: the server's load 0 in two readings QUIET_GAP s
#             apart, at most QUIET_WAIT s (the last three nights the server
#             was in use at 00-02 MSK; past 00:50 the chain could not end
#             before the host's window of 04:00) - else NIGHT STOPPED, nothing
#             touched;
#           2 the decode-consistency references on production, one per salt
#             of SALTS (never used on the boot that serves; every prompt with
#             a salt of its own - a cold first ask on every boot) - a salt
#             whose reference fails is not read on the candidate;
#           3 pre44.sh: the before pass, then the baseline arm (about 40 min;
#             nothing is stopped);
#           4 the chain, each in its place: the hold (bench_hold5443.sh:
#             busy for the host's quiet check while the chain runs - released
#             by this script at its end, on every path), then guard5443.sh
#             and trial5443-go.sh in the foreground (they only start their
#             detached parts, or refuse), then detached kept5443.sh,
#             probes5443.sh, dc5443.sh, postwait44.sh, deadline5443.sh;
#           5 the follow: until production serves with its image and nothing
#             of the chain runs, or FOLLOW_WAIT is over; then the calibration:
#             the first salt's reference once more on the production that is
#             back (a new boot, a cold reading - what one function reads like
#             on two boots; the reading rule's point 8 names it). The last line
#             is NIGHT DONE or NIGHT: ... .
# It stops nothing and switches nothing itself: the trial's driver and the
# fixed guard do. A launcher that refuses stops the chain: the guard's ON file
# is removed (the guard leaves by itself), nothing else is launched.
# Knobs for the mock test (tests/night5443-mock-test.sh): RUN, D, J, K, HERE,
# N, LOG, START, QUIET_WAIT, QUIET_GAP, FOLLOW_WAIT, POLL, GAP, PROD_IMAGE,
# FORK, STOCK, HEAD, BASE, IMAGE, CONFIG, GUARD_SHA, SALTS, DCTAG, DC, PRE,
# GUARD, TRIAL, KEPT, PROBES, DCW, POSTWAIT, DEADLINE, STATUS, ON, HOLD,
# RELEASE, GL, AFTERTAG, and the commands HEALTHY_CMD, IMG_CMD, OTHERS_CMD, DRIVERS_CMD,
# WATCHERS_CMD, TREE_CMD, IMAGE_CMD, CONFIG_CMD, GUARD_SHA_CMD, LOAD_CMD,
# HOLD_CMD, GUARD_CMD.
set -u
RUN=${RUN:-/root/qwen38fn}
K=${K:-$RUN/runs/nd/trial-44d1-20261214}      # the kit of 2026-12-14 as it ran
J=${J:-$RUN/runs/jump-next}
HERE=${HERE:-$(dirname "$(readlink -f "$0")")}   # this night's scripts, beside this one
N=${N:-$K/night5443}                          # the night's own marks
LOG=${LOG:-$N/night5443.log}
START=${START:-$(TZ=Europe/Moscow date -d '2026-12-16 23:30:00' +%s)}
QUIET_WAIT=${QUIET_WAIT:-4800}                # 80 min: the gate must pass by 00:50 MSK
QUIET_GAP=${QUIET_GAP:-120}
FOLLOW_WAIT=${FOLLOW_WAIT:-13200}             # 3 h 40 min: the arm 40 min, the trial 2 h, the post pass 25 min
POLL=${POLL:-30}
GAP=${GAP:-3}                                 # between the detached launches
PROD_IMAGE=${PROD_IMAGE:-vllm-jump-test:f8d35134}
FORK=${FORK:-/root/src/vllm-jump/watch-20261215-fork}
STOCK=${STOCK:-/root/src/vllm-jump/watch-20261215-stock}
HEAD=${HEAD:-29319c7f57}
BASE=${BASE:-5443de9e975463966b139b7d0432f074b3f0cfc2}
IMAGE=${IMAGE:-vllm-jump-test:5443de9e}
CONFIG=${CONFIG:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
GUARD_SHA=${GUARD_SHA:-4c1682a87b01f5ae}
SALTS=${SALTS:-"15110201 15110301"}
DCTAG=${DCTAG:-prod5443}
AFTERTAG=${AFTERTAG:-$DCTAG-after}           # the calibration reading on the production that is back
ROWS=${DC_SALT_ROWS:-1}                        # every prompt with a salt of its own: a cold first ask on every boot
DC=${DC:-$J/scripts/probes/decode-consistency.sh}
PRE=${PRE:-$K/pre44.sh}
GUARD=${GUARD:-$HERE/guard5443.sh}
TRIAL=${TRIAL:-$HERE/trial5443-go.sh}
KEPT=${KEPT:-$HERE/kept5443.sh}
PROBES=${PROBES:-$HERE/probes5443.sh}
DCW=${DCW:-$HERE/dc5443.sh}
POSTWAIT=${POSTWAIT:-$K/postwait44.sh}
DEADLINE=${DEADLINE:-$HERE/deadline5443.sh}
STATUS=${STATUS:-$J/trial.status}
ON=${ON:-$K/guard.on}
GL=${GL:-$K/guard.log}                       # the fixed guard's log (guard44.sh truncates it at its start)
HOLD=${HOLD:-$HERE/bench_hold5443.sh}
RELEASE=${RELEASE:-$N/hold.release}
F='api[_-]?key|secret|password|bearer'
mkdir -p "$N"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
stop() { say "NIGHT STOPPED: $*"; exit 1; }
# the hold is released whenever this script ends after it was started
hold_started=
hold_release() { [ -z "$hold_started" ] || touch "$RELEASE" 2>/dev/null; return 0; }
trap hold_release EXIT
# the knob commands run in subshells: whatever they leave behind (an exit
# included) ends there, not here
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
img() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
others() {
  if [ -n "${OTHERS_CMD:-}" ]; then ( eval "$OTHERS_CMD" )
  else docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$' | tr '\n' ' '; fi
}
drivers() {
  if [ -n "${DRIVERS_CMD:-}" ]; then ( eval "$DRIVERS_CMD" )
  else pgrep -fc "$K/bin/[b]ase-trial\.sh|$K/bin/[b]ase-arm\.sh|[a]b_run\.sh|runs/jump-next/scripts/[s]witch-to\.sh|[d]eep-logprob|[j]ump-deepcheck|$K/bin2/[s]econd-boot\.sh|[u]pstream-prep\.sh" || true; fi
}
watchers() {
  if [ -n "${WATCHERS_CMD:-}" ]; then ( eval "$WATCHERS_CMD" )
  else pgrep -fc "$K/bin2/[t]rial-guard\.sh|$K/[k]ept44\.sh|$K/[p]robes44\.sh|[d]c5443\.sh|$K/[p]ostwait44\.sh" || true; fi
}
tree_state() {
  if [ -n "${TREE_CMD:-}" ]; then ( eval "$TREE_CMD" )
  else
    [ -d "$FORK" ] || { echo "the candidate tree is not at $FORK"; return; }
    [ -d "$STOCK" ] || { echo "the stock tree is not at $STOCK"; return; }
    [ -z "$(git -C "$FORK" status --porcelain)" ] || { echo "the candidate tree is dirty"; return; }
    [ "$(git -C "$FORK" rev-parse --short=10 HEAD)" = "$HEAD" ] || { echo "the candidate tree is at $(git -C "$FORK" rev-parse --short=10 HEAD), not at $HEAD"; return; }
    [ "$(git -C "$FORK" rev-parse HEAD~1)" = "$BASE" ] || { echo "the candidate tree's parent is $(git -C "$FORK" rev-parse --short=10 HEAD~1), not the base ${BASE:0:10}"; return; }
    [ "$(git -C "$STOCK" rev-parse HEAD)" = "$BASE" ] || { echo "the stock tree is at $(git -C "$STOCK" rev-parse --short=10 HEAD), not the base ${BASE:0:10}"; return; }
    /usr/bin/grep -q "_post_recvs(len(self.queue))" "$FORK/vllm/v1/worker/gpu/pp_utils.py" || { echo "the hand-off fix is not in the candidate tree (pp_utils.py)"; return; }
    echo ok
  fi
}
image_there() {
  if [ -n "${IMAGE_CMD:-}" ]; then ( eval "$IMAGE_CMD" )
  else docker images --format '{{.Repository}}:{{.Tag}}' | /usr/bin/grep -qx "$IMAGE" && echo yes || echo no; fi
}
config_state() {
  if [ -n "${CONFIG_CMD:-}" ]; then ( eval "$CONFIG_CMD" )
  else
    [ -f "$CONFIG" ] || { echo "the gated config is not at $CONFIG"; return; }
    [ "$(sha256sum "$CONFIG" | cut -c1-16)" = c7b6ac968cb98213 ] || { echo "the config is $(sha256sum "$CONFIG" | cut -c1-16), not the gated one (c7b6ac968cb98213)"; return; }
    echo ok
  fi
}
guard_state() {
  if [ -n "${GUARD_SHA_CMD:-}" ]; then ( eval "$GUARD_SHA_CMD" )
  else
    [ -f "$K/bin2/trial-guard.sh" ] || { echo "the fixed guard is not at $K/bin2"; return; }
    [ "$(sha256sum "$K/bin2/trial-guard.sh" | cut -c1-16)" = "$GUARD_SHA" ] || { echo "the guard is $(sha256sum "$K/bin2/trial-guard.sh" | cut -c1-16), not the fixed one ($GUARD_SHA)"; return; }
    for s in pre44.sh guard44.sh trial44.sh kept44.sh probes44.sh postwait44.sh post44.sh deadline44.sh bin/base-trial.sh; do
      [ -f "$K/$s" ] || { echo "$K/$s is not there"; return; }
    done
    echo ok
  fi
}
# the server's load: the requests running and waiting (vLLM's /metrics); x when it cannot be read
load() {
  if [ -n "${LOAD_CMD:-}" ]; then ( eval "$LOAD_CMD" )
  else
    curl -s -m 10 http://127.0.0.1:8080/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ { n++; s += $NF } END { if (n == 0) print "x"; else printf "%d", s + 0 }'
  fi
}
guard_runs() {  # the fixed guard runs
  if [ -n "${GUARD_CMD:-}" ]; then ( eval "$GUARD_CMD" )
  else pgrep -f "$K/bin2/[t]rial-guard\.sh" > /dev/null; fi
}
hold_on() {  # a hold runs (this chain's, or one left by an earlier chain)
  if [ -n "${HOLD_CMD:-}" ]; then ( eval "$HOLD_CMD" )
  else pgrep -f "[b]ench_hold5443\.sh" > /dev/null; fi
}
prod_serves() { [ "$(img)" = "$PROD_IMAGE" ] && healthy; }
checks() {
  local why
  healthy || stop "nothing serves (health is not 200)"
  [ "$(img)" = "$PROD_IMAGE" ] || stop "not production's image that serves: $(img)"
  [ -z "$(others)" ] || stop "another container runs: $(others)"
  [ "$(drivers)" = 0 ] || stop "$(drivers) driver(s) or watcher(s) of a trial or a window run"
  [ "$(watchers)" = 0 ] || stop "$(watchers) guard or watcher(s) of a trial run"
  # the fixed guard leaves its ON file when it ends by its own restore: a
  # file of an earlier trial, with no guard running and a log that ends with
  # the guard's own last word, is set aside - anything else is a guard that is on
  if [ -e "$ON" ]; then
    ! guard_runs || stop "the fixed guard runs and its ON file is there ($ON): a trial's guard is on"
    gl=$(tail -n 1 "$GL" 2>/dev/null)
    case "$gl" in
      *"the switch ended rc="*|*"production is back; the guard leaves"*|*"guard off by hand"*) ;;
      *) stop "the guard's ON file is there ($ON) and its log does not end with the guard's own last word (the last line: $(echo "$gl" | cut -c1-80)): a trial's guard is on or was not closed" ;;
    esac
    mv "$ON" "$N/guard.on.$(date -u +%Y%m%dT%H%M%SZ).prev" && say "the guard's ON file of an earlier trial is set aside: no guard runs, its log ends with its own last word"
  fi
  ! hold_on || stop "a hold of an earlier chain still runs (bench_hold5443.sh): end it first (touch its release file), then start"
  why=$(tree_state); [ "$why" = ok ] || stop "$why"
  [ "$(image_there)" = yes ] || stop "the candidate's image $IMAGE is not on the rig"
  why=$(config_state); [ "$why" = ok ] || stop "$why"
  why=$(guard_state); [ "$why" = ok ] || stop "$why"
  for s in "$HOLD" "$GUARD" "$TRIAL" "$KEPT" "$PROBES" "$DCW" "$POSTWAIT" "$DEADLINE" "$PRE" "$DC"; do
    [ -f "$s" ] || stop "$s is not there"
  done
}
plan() {
  say "the plan: the start $(TZ=Europe/Moscow date -d "@$START" '+%F %T') MSK; the quiet gate (two readings $QUIET_GAP s apart, at most $QUIET_WAIT s); the decode-consistency references on production (salts $SALTS); $PRE (the before pass, the baseline arm); then the hold $HOLD, $GUARD, $TRIAL, and detached $KEPT, $PROBES, $DCW, $POSTWAIT, $DEADLINE; the follow at most $FOLLOW_WAIT s"
  say "the candidate: ${BASE:0:10} + the hand port $HEAD ($FORK), the stock tree $STOCK, the image $IMAGE, the config $(basename "$CONFIG")"
}
case "${1:-go}" in
  check) checks; plan; say "CHECK OK: everything is in place; nothing was started"; exit 0 ;;
  go) ;;
  *) echo "usage: night5443.sh [check|go]" >&2; exit 2 ;;
esac
say "armed: the start $(TZ=Europe/Moscow date -d "@$START" '+%F %T') MSK"
while [ "$(date +%s)" -lt "$START" ]; do sleep "$POLL"; done
: > "$N/night.start"
say "the night begins: the checks"
checks
plan
# 1 the quiet gate
say "the quiet gate: the server's load 0 in two readings $QUIET_GAP s apart, at most $QUIET_WAIT s"
t0=$(date +%s); quiet=0
while [ $(( $(date +%s) - t0 )) -lt "$QUIET_WAIT" ]; do
  a=$(load)
  if [ "$a" = 0 ]; then
    sleep "$QUIET_GAP"
    [ "$(load)" = 0 ] && { quiet=1; break; }
  else
    sleep "$POLL"
  fi
done
[ "$quiet" = 1 ] || stop "the server was not quiet for $QUIET_GAP s in $QUIET_WAIT s (the last load: $(load))"
healthy || stop "nothing serves after the quiet gate"
# 2 the decode-consistency references on production
: > "$N/dc.salts"
i=0
for s in $SALTS; do
  i=$((i + 1))
  suf=$(printf '\\%03o' $((96 + i)))
  suf=$(printf "$suf")
  t=$(date +%s)
  ( cd "$RUN" && DC_SALT="$s" DC_SALT_ROWS="$ROWS" timeout 600 bash "$DC" "$DCTAG-$suf" 150 ) 2>&1 | /usr/bin/grep -viE "$F" >> "$LOG"
  rc=${PIPESTATUS[0]}
  el=$(( $(date +%s) - t ))
  if [ "$rc" = 0 ] && [ -f "$J/dc-$DCTAG-$suf.json" ]; then
    echo "$s" >> "$N/dc.salts"
    say "the decode-consistency reference $suf (salt $s) on production: rc=$rc in $el s"
  else
    say "NOTE: the decode-consistency reference $suf (salt $s) failed on production (rc=$rc in $el s) - the short steps are not read with it"
  fi
done
healthy && [ "$(img)" = "$PROD_IMAGE" ] || stop "production does not serve after the references"
# 3 the before pass and the baseline arm
say "pre44.sh: the before pass, then the baseline arm (about 40 min); nothing is stopped"
t=$(date +%s)
( cd "$RUN" && timeout 7200 bash "$PRE" ) 2>&1 | /usr/bin/grep -viE "$F" >> "$LOG"
rc=${PIPESTATUS[0]}
tag=$(cat "$K/baseline.tag" 2>/dev/null)
if [ "$rc" != 0 ] || [ -z "$tag" ] || ! /usr/bin/grep -q "PRE DONE: baseline $tag; health 200" "$LOG"; then
  stop "the baseline arm is not done (rc=$rc, tag ${tag:-none}) - the chain is not started"
fi
say "the baseline arm $tag is done ($(( $(date +%s) - t )) s)"
prod_serves || stop "production does not serve after the arm - the chain is not started"
# 4 the chain: the hold first - busy for the host's quiet check while it runs
rm -f "$RELEASE"
( cd "$RUN" && setsid nohup bash "$HOLD" > "$N/$(basename "$HOLD").out" 2>&1 < /dev/null & )
sleep "$GAP"
hold_started=1
hold_on && say "the hold is on ($HOLD): busy for the host's quiet check until this script ends" || say "NOTE: the hold does not run after its start ($HOLD) - the host's quiet check does not know this chain"
g=$( cd "$RUN" && bash "$GUARD" 2>&1 | /usr/bin/grep -viE "$F" )
echo "$g" >> "$LOG"
case "$g" in
  *"the fixed guard is on"*) ;;
  *) say "the guard did not start: $(echo "$g" | tail -n 1 | cut -c1-200)"; stop "the chain is not started" ;;
esac
t=$( cd "$RUN" && bash "$TRIAL" 2>&1 | /usr/bin/grep -viE "$F" )
echo "$t" >> "$LOG"
case "$t" in
  *"started, pid"*) ;;
  *) rm -f "$ON"; say "the guard's ON file is removed: the guard leaves by itself"; stop "the trial's launcher: $(echo "$t" | tail -n 1 | cut -c1-240)" ;;
esac
for w in "$KEPT" "$PROBES" "$DCW" "$POSTWAIT" "$DEADLINE"; do
  ( cd "$RUN" && setsid nohup bash "$w" > "$N/$(basename "$w").out" 2>&1 < /dev/null & )
  sleep "$GAP"
done
say "the chain is on: $(echo "$t" | tail -n 1 | cut -c1-80); the watchers started"
# 5 the follow
t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt "$FOLLOW_WAIT" ]; do
  sleep "$POLL"
  if prod_serves && [ "$(watchers)" = 0 ] && [ "$(drivers)" = 0 ] && [ "$STATUS" -nt "$N/night.start" ] 2>/dev/null; then
    # the calibration: production's boot after the restore against its boot before (the reference of the first salt)
    s=$(head -n 1 "$N/dc.salts" 2>/dev/null)
    if [ -n "${s// /}" ]; then
      t=$(date +%s)
      ( cd "$RUN" && DC_SALT="$s" DC_SALT_ROWS="$ROWS" timeout 600 bash "$DC" "$AFTERTAG-a" 150 ) 2>&1 | /usr/bin/grep -viE "$F" >> "$LOG"
      rc=${PIPESTATUS[0]}
      if [ "$rc" = 0 ] && [ -f "$J/dc-$AFTERTAG-a.json" ]; then say "the calibration reading on the production that is back (salt $s): rc=$rc in $(( $(date +%s) - t )) s"
      else say "NOTE: the calibration reading on the production that is back failed (rc=$rc) - production's two boots are not compared"; fi
    fi
    say "NIGHT DONE: production serves (health 200, the image $PROD_IMAGE) $(( ($(date +%s) - t0) / 60 )) min after the chain; the trial's last mark: $(tail -n 1 "$STATUS" | cut -c1-160)"
    exit 0
  fi
done
say "NIGHT: the follow's $FOLLOW_WAIT s are over - health $(healthy && echo 200 || echo down), the image $(img), watchers $(watchers), drivers $(drivers); the trial's last mark: $(tail -n 1 "$STATUS" 2>/dev/null | cut -c1-160)"
exit 1
