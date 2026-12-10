#!/bin/bash
# upstream-prep.sh - the "pull" of the upstream watch, on CT 101, detached: a
# candidate base (the newest vLLM nightly) prepared and tested BESIDE production.
# What it makes: the nightly's image and its test image; two worktrees (the
# plain base, and the base plus the fork's increment as one commit on
# jump/watch-<date>); and the checks that need no server down - ruff, the
# production yml against the new base's argument parser and engine config, the
# CPU suites of base-trial.sh stock against the fork one container at a time,
# the QSA warm check on one GPU. What it never does: stop, switch or write
# anything of production's - the serving container, its image, its tree, its
# launcher, its yml. A trial with the server down stays the user's word.
#
# The script and everything it calls live in one directory (BIN), pushed by
# scripts/upstream-run.sh; nothing elsewhere on the CT is overwritten.
#
# usage (from scripts/upstream-run.sh; inside CT 101, detached):
#   NEW_BASE=<40 hex> NEW_IMAGE=vllm-jump-test:<sha8> DIFF=<the pre-flight diff> \
#   PROD_IMAGE=… PROD_LAUNCH_SHA16=… PROD_YML_SHA16=… PROD_HEAD=… \
#   setsid nohup bash <BIN>/upstream-prep.sh >/dev/null 2>&1 </dev/null &
# env
#   DATE              the run's name (default: today, UTC); names the worktrees
#                     and the status file
#   DRY=1             the preconditions and the plan printed, then exit: nothing
#                     is made
#   BIN               the directory of the scripts this calls (default: this
#                     script's)
#   GPU               the card of the warm check (default 1)
#   MIN_FREE_GB       free space the image steps need (default 120)
#   IDLE_WAIT_MIN     minutes to wait for two quiet minutes on the server, at the
#                     start and again before docker load (default 30; 0 = only
#                     look once)
#   HEADROOM_MIN_GIB  anon pages free below the PLE holder's guard line before
#                     the run may start (default 5 = a 4g cap and the margin:
#                     the spec suite takes 3.23 GiB, measured 2026-12-07, so a
#                     3g cap would kill it)
#   MEM_MARGIN_GIB    anon the suite containers' cap keeps free below that line
#                     (default 1.0: a side container that imports vLLM takes
#                     about 3 GiB, and the cap is cut to whole GiB); MEM_MAX =
#                     the cap's ceiling (default 6g); MEM = the cap itself, given
#   GUARD_STOP_GIB    how close anon may come to the line before the suites are
#                     stopped (default 0.7): the holder of the PLE table looks
#                     every 30 s, this every 2
#   While the suites run the watchdog (every 2 s) stops the whole set - the
#   running container and base-trial.sh - at the first of: anon that close to
#   the line, the holder no longer locked, the server in use again (a request
#   running or waiting for 30 s, three finished in 30 s or in 10 minutes),
#   production's /health failing twice. Each is a stop ("WATCH STOPPED"), not a verdict
#   about the base: the pull stays pending.
#   The second look: the test ids that fail on the fork tree and not on the
#   stock one are not taken as they come - every suite with such ids runs once
#   more on the fork tree (base-trial.sh with AGAIN_ONLY), and only the ids
#   that fail again count against the port (2026-12-05: ten, none on the rerun).
#   The status file is the day's: a second start of the day is refused.
#   The suites of a day are resumable: what an earlier run of the day finished
#   on the same image and the same two trees is taken as it is (base-trial.sh
#   RESUME_DIR), and only the missing suites run.
#   RETAIN_BELOW_GB   the retention (below) runs when free space is under this
#                     (default 400)
#   RETENTION_TEST=1  a rehearsal of the retention on a throwaway tag, then exit
# Status: runs/nd/watch/<DATE>.status, one line per mark; the last line is
#   WATCH DONE: <verdict> | WATCH STOPPED: <why> | WATCH END before the end
# The run's files: runs/nd/watch/<DATE>/ (prep.log among them).
#
# The retention is the one place in this repository that removes images, and it
# is narrow: only what runs/nd/watch/registry.txt lists as made here, only
# candidates older than the newest tested one, never the serving container's
# image, never a tag a container or a launcher names. Their worktrees and
# branches go with them. It runs only when free space is under RETAIN_BELOW_GB.
#
# The key is read from the environment and used in headers only.
set -u
RUN=/root/qwen38fn
W=$RUN/runs/nd/watch
DATE=${DATE:-$(date -u +%Y%m%d)}
D=$W/$DATE
S=$W/$DATE.status
BIN=${BIN:-$(dirname "$(readlink -f "$0")")}
SRC=/root/src/vllm-jump
PROD_TREE=$SRC/develop-next
YML=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
LAUNCH=$RUN/run-qwen38fn-jump.sh
PLE=$RUN/runs/nd/ple-lock.status
REG=$W/registry.txt
LOG=$D/prep.log
F='api[_-]?key|secret|password|bearer'
DRY=${DRY:-0}
GPU=${GPU:-1}
MIN_FREE_GB=${MIN_FREE_GB:-120}
IDLE_WAIT_MIN=${IDLE_WAIT_MIN:-30}
HEADROOM_MIN_GIB=${HEADROOM_MIN_GIB:-5}
MEM_MARGIN_GIB=${MEM_MARGIN_GIB:-1.0}
MEM_MAX=${MEM_MAX:-6g}
GUARD_STOP_GIB=${GUARD_STOP_GIB:-0.7}
RETAIN_BELOW_GB=${RETAIN_BELOW_GB:-400}
NEW_BASE=${NEW_BASE:-}
NEW_IMAGE=${NEW_IMAGE:-}
NIGHTLY_TAG=${NIGHTLY_TAG:-vllm/vllm-openai:nightly-$NEW_BASE}
DIFF=${DIFF:-}
PROD_IMAGE=${PROD_IMAGE:-}
PROD_LAUNCH_SHA16=${PROD_LAUNCH_SHA16:-}
PROD_YML_SHA16=${PROD_YML_SHA16:-}
PROD_HEAD=${PROD_HEAD:-}
STOCK=$SRC/watch-$DATE-stock
FORK=$SRC/watch-$DATE-fork
BR=jump/watch-$DATE
DONE=0
LAST=""
WATCHDOG=""
CAP=""
AMAX=0; ANON0=0; FREE0=0; PLE0=""
SUITES_RC=0; SUITES_MIN=0; SUITES_LAST=""; SUITES_TOTAL="?"; SUITES_NEW=""; SUITES_NOTRUN=""; SUITES_NOTE=""; SUITES_PEAK=0; SUITES_FLAKY=0; SUITES_FLAKYNOTE=""; SUITES_RESUMED=0; RESUMENOTE=""; SUITES_RUNS=0; RUNSNOTE=""; BT_STAMP=""
CONFIG_RC=0; CONFIG=""
WARM_RC=0
LINT=""
T_RUN=""; T_IMG=""
mkdir -p "$D" "$W"
exec 3>&1
# A second start of the day would take the running one's status file from under
# it: refused here, before anything is touched (said to the caller only - a line
# in the status file would end the running one's follower).
if [ "${RETENTION_TEST:-0}" != 1 ] && [ "$(pgrep -fc 'upstream-prep\.sh')" -gt 1 ]; then
  echo "$(date -u +%FT%TZ) WATCH STOPPED: another upstream-prep.sh is running (pid $$ came second): not started, nothing touched" >&3
  exit 1
fi
[ -f "$S" ] && mv "$S" "$S.$(date -u +%Y%m%dT%H%M%SZ)"
: > "$S"

say() {  # a mark: the status, the log, and the terminal of a dry run
  local l
  l="$(date -u +%FT%TZ) $*"
  echo "$l" >> "$LOG"
  echo "$l" >> "$S"
  LAST="$*"
  [ "$DRY" = 1 ] && echo "$l" >&3
  return 0
}
stop() { say "WATCH STOPPED: $*"; exit 1; }
on_exit() {
  [ -n "$WATCHDOG" ] && { touch "$D/watchdog.stop"; kill "$WATCHDOG" 2>/dev/null; }
  case "$LAST" in
    WATCH\ *) ;;
    *) [ "$DONE" = 1 ] || say "WATCH END before the end (last mark: $LAST)" ;;
  esac
  # what a stopped run leaves is brought back like a finished one's (the line
  # goes to the log only: the status keeps its last mark, the stop itself)
  if [ "$DRY" != 1 ] && [ "$DONE" != 1 ] && [ -f "$D/image-sanity.out" ] \
     && tar czf "$W/$DATE-results.tgz" -C "$W" --exclude="$DATE/oci" --exclude="$DATE/test-image" "$DATE" registry.txt 2>>"$LOG" < /dev/null; then
    echo "$(date -u +%FT%TZ) RESULTS (after a stop): $W/$DATE-results.tgz" >> "$LOG"
  fi
}
trap on_exit EXIT

# shellcheck disable=SC1091
source /root/.qwen38fn_env
code() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
metric() { curl -s -m 10 http://127.0.0.1:8080/metrics | grep -E "^$1" | awk '{s+=$NF} END {printf "%d", s}'; }
load() { echo $(( $(metric 'vllm:num_requests_running\{') + $(metric 'vllm:num_requests_waiting\{') )); }
reqs() { metric 'vllm:request_success_total\{'; }
anon_gib() { awk '/^anon /{printf "%.2f", $2/2^30}' /sys/fs/cgroup/memory.stat; }
ple_field() { sed -n "s/^$1=//p" "$PLE" 2>/dev/null | head -n 1; }
ple_state() { ple_field state; }
ple_pct() { python3 "$RUN/tools/ple_lock.py" 2>&1 | grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1; }
free_gb() { df -B1 --output=avail / | tail -n 1 | awk '{printf "%d", $1/2^30}'; }
sha16() { sha256sum "$1" 2>/dev/null | cut -c1-16; }
serving_image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
GD=$(git -C "$PROD_TREE" rev-parse --git-common-dir 2>/dev/null || true)
G() { git --git-dir="$GD" "$@"; }

# ------------------------------------------------------------ the preconditions
preconditions() {
  local busy h r0 r stable t0 amax anon0 head
  busy=$(pgrep -fc 'switch-to\.sh|base-trial\.sh|fullchain|qref-series|tree-suites|upstream-prep\.sh')
  [ "$busy" -le 1 ] || stop "a switch, a trial or a series is running ($busy processes)"
  [ "$(docker ps -q | wc -l)" = 1 ] || stop "another container is running: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  [[ "$NEW_BASE" =~ ^[0-9a-f]{40}$ ]] || stop "NEW_BASE is not a commit (${NEW_BASE:-unset})"
  [ "$NEW_IMAGE" = "vllm-jump-test:${NEW_BASE:0:8}" ] || stop "NEW_IMAGE must be vllm-jump-test:${NEW_BASE:0:8} (got ${NEW_IMAGE:-unset})"
  [ -n "$PROD_IMAGE" ] && [ -n "$PROD_LAUNCH_SHA16" ] && [ -n "$PROD_YML_SHA16" ] && [ -n "$PROD_HEAD" ] \
    || stop "PROD_IMAGE, PROD_LAUNCH_SHA16, PROD_YML_SHA16 and PROD_HEAD are required: what production must look like"
  [ -s "$DIFF" ] || stop "the pre-flight diff ${DIFF:-unset} is missing or empty"
  for f in oci-fetch.py base-trial.sh jump-test.sh jump-lint.sh jump-config-check.py tree_run.sh \
           qsa_warmcheck.sh qsa_warmcheck.py jump-test.Dockerfile; do
    [ -f "$BIN/$f" ] || stop "missing $BIN/$f"
  done
  [ -n "$GD" ] || stop "cannot find the git directory of $PROD_TREE"
  [ -f "$PLE" ] || stop "no PLE holder status at $PLE (ple-lock.service)"
  [ "$(health)" = 200 ] || stop "production does not answer /health with 200"
  [ "$(code)" = 200 ] || stop "production does not answer /v1/models with 200"
  # an nftables flush takes docker's chains away, and then no container gets
  # its rules (2026-12-09: 9 min 20 s with production down): the suite
  # containers would die at their start
  iptables -t nat -S DOCKER > /dev/null 2>&1 \
    || stop "docker has no DOCKER chain in the nat table (an nftables flush): its containers cannot start - restart docker in CT 101 first"
  [ "$(serving_image)" = "$PROD_IMAGE" ] || stop "the serving container is on $(serving_image), not on $PROD_IMAGE"
  [ "$(sha16 "$LAUNCH")" = "$PROD_LAUNCH_SHA16" ] || stop "the production launcher is not the expected one ($(sha16 "$LAUNCH"))"
  [ "$(sha16 "$YML")" = "$PROD_YML_SHA16" ] || stop "the production yml is not the expected one ($(sha16 "$YML"))"
  [ -z "$(git -C "$PROD_TREE" status --porcelain)" ] || stop "the fork tree is dirty"
  [ "$(git -C "$PROD_TREE" rev-parse --short=10 HEAD)" = "$PROD_HEAD" ] || stop "the fork tree is at $(git -C "$PROD_TREE" rev-parse --short=10 HEAD), not at $PROD_HEAD"
  h=$(TZ=Europe/Moscow date +%H)
  # the host updates itself between 04:00 and 08:00 MSK: a run that starts after
  # 02:00 could still be in its suites when the host goes down
  case "$h" in 04|05|06|07) stop "inside the host update window (04:00-08:00 MSK: it is $h there)" ;; esac
  case "$h" in 02|03) stop "too close to the host update window (04:00-08:00 MSK: it is $h there)" ;; esac
  [ "$(free_gb)" -ge "$MIN_FREE_GB" ] || stop "free space $(free_gb) GiB is under the $MIN_FREE_GB the image steps need"
  [ "$(ple_state)" = locked ] || stop "the PLE table is not locked (the holder's state: $(ple_state))"
  PLE0=$(ple_pct)
  amax=$(ple_field anon_max)
  anon0=$(anon_gib)
  head=$(awk -v a="$amax" -v b="$anon0" 'BEGIN{printf "%.2f", a-b}')
  awk -v a="$head" -v b="$HEADROOM_MIN_GIB" 'BEGIN{exit !(a>=b)}' \
    || stop "anon $anon0 GiB of the guard line $amax GiB leaves $head GiB - under the $HEADROOM_MIN_GIB the suites need (a 4g cap and the margin; the spec suite takes 3.2)"
  CAP=$(awk -v a="$amax" -v b="$anon0" -v m="$MEM_MARGIN_GIB" -v x="${MEM_MAX%[gG]}" \
    'BEGIN{c=a-b-m; if (c>x) c=x; if (c<1) c=1; printf "%dg", int(c)}')
  [ -n "${MEM:-}" ] && CAP=$MEM
  quiet "at the start"
  AMAX=$amax; ANON0=$anon0; FREE0=$(free_gb)
  say "PRECONDITIONS ok: health 200, production on $PROD_IMAGE / $PROD_HEAD, launcher and yml as expected, PLE $PLE0, anon $anon0 GiB of the guard line $amax GiB (side containers capped at $CAP), $FREE0 GiB free, the server quiet"
}

# ------------------------------------------------------------- the quiet gate
quiet() {  # two quiet minutes on the server before something heavy (IDLE_WAIT_MIN=0: one look)
  local r r0 stable t0
  if [ "$IDLE_WAIT_MIN" = 0 ]; then
    [ "$(load)" = 0 ] || stop "the rig is in use ($1: load $(load))"
    return 0
  fi
  r0=-1; stable=0; t0=$(date +%s)
  while :; do
    r=$(reqs)
    if [ "$(load)" = 0 ] && [ "$r" = "$r0" ]; then stable=$((stable + 30)); else stable=0; fi
    r0=$r
    [ "$stable" -ge 120 ] && return 0
    [ $(( $(date +%s) - t0 )) -ge $((IDLE_WAIT_MIN * 60)) ] && stop "the rig is in use: requests keep coming ($1: load $(load))"
    sleep 30
  done
}

relocks_since() {  # how many times the PLE holder released and took its lock again since the minute given
  awk -v t="$1" '$1 >= t && /relocking|GUARD/ {n++} END {print n + 0}' "$RUN/runs/ple-lock.log" 2>/dev/null
}

# ------------------------------------------------------------------- the image
image() {
  local t0 t1 rl
  T_IMG=$(date -u +%FT%R)
  if ! docker image inspect "$NIGHTLY_TAG" > /dev/null 2>&1; then
    say "IMAGE: fetching $NIGHTLY_TAG blob by blob (scripts/oci-fetch.py)"
    mkdir -p "$D/oci"
    t0=$(date +%s)
    python3 -I "$BIN/oci-fetch.py" "nightly-$NEW_BASE" "$D/oci" > "$D/oci-fetch.out" 2>&1 \
      || stop "the fetch of the nightly failed, rc=$?: $(tail -n 2 "$D/oci-fetch.out" | tr '\n' ';' | cut -c1-200)"
    t1=$(date +%s)
    say "IMAGE: fetched in $((t1 - t0)) s: $(grep -E '^layout complete|^to fetch' "$D/oci-fetch.out" | tr '\n' ';' | cut -c1-160)"
    tar -cf "$D/image.oci.tar" -C "$D/oci" oci-layout index.json blobs || stop "the OCI layout cannot be tarred"
    # the load streams 36 GB through the page cache: the server is quiet when it starts
    quiet "before the load"
    docker load -i "$D/image.oci.tar" > "$D/docker-load.out" 2>&1 || stop "docker load failed, rc=$?: $(tail -n 2 "$D/docker-load.out" | cut -c1-160)"
    rm -f "$D/image.oci.tar"
    say "IMAGE: loaded in $(( $(date +%s) - t1 )) s: $(tail -n 1 "$D/docker-load.out" | cut -c1-160)"
  else
    say "IMAGE: $NIGHTLY_TAG is on the rig already"
  fi
  docker image inspect "$NIGHTLY_TAG" > /dev/null 2>&1 || stop "the nightly is not on the rig after the load"
  if ! docker image inspect "$NEW_IMAGE" > /dev/null 2>&1; then
    say "IMAGE: building $NEW_IMAGE (docker/jump-test.Dockerfile: the test packages and ruff)"
    mkdir -p "$D/test-image"
    cp "$BIN/jump-test.Dockerfile" "$D/test-image/Dockerfile"
    t0=$(date +%s)
    ( cd "$D/test-image" && docker build --build-arg "BASE=$NIGHTLY_TAG" -t "$NEW_IMAGE" . ) > "$D/docker-build.out" 2>&1 \
      || stop "docker build failed, rc=$?: $(tail -n 3 "$D/docker-build.out" | tr '\n' ';' | cut -c1-200)"
    say "IMAGE: built in $(( $(date +%s) - t0 )) s: $(docker image inspect -f '{{.Id}}' "$NEW_IMAGE" | cut -c8-19), $(docker image inspect -f '{{.Size}}' "$NEW_IMAGE" | awk '{printf "%.1f GB", $1/1e9}')"
  else
    say "IMAGE: $NEW_IMAGE is on the rig already"
  fi
  timeout 600 docker run --rm --network none --memory 2g --cpus 4 --entrypoint bash "$NEW_IMAGE" -c '
    python3 -I -c "
import os, sys
import torch, transformers, triton, vllm
print(\"python\", sys.version.split()[0], \"| torch\", torch.__version__, \"| transformers\", transformers.__version__, \"| triton\", triton.__version__)
from vllm import _version as v
print(\"vllm\", getattr(v, \"__version__\", \"?\"), \"commit\", str(getattr(v, \"__git_commit__\", \"?\"))[:10])
"' > "$D/image-sanity.out" 2>&1 || stop "the test image does not import torch/vllm: $(tail -n 3 "$D/image-sanity.out" | tr '\n' ';' | cut -c1-200)"
  say "IMAGE ok: $(tr '\n' ';' < "$D/image-sanity.out" | cut -c1-230); $(free_gb) GiB free"
  # The image steps churn the page cache the way a server start does, and the PLE
  # holder answers a few lost locked pages by taking its whole lock again (it
  # re-reads up to 47 GiB, a minute at the disk's speed): said, not hidden.
  rl=$(relocks_since "$T_IMG")
  [ "$rl" = 0 ] || say "IMAGE: NOTE the PLE holder took its lock again $rl time(s) during the image steps (runs/ple-lock.log); the table now $(ple_pct), the lock $(ple_state)"
  # one "created" line per candidate, whatever a retry does
  grep -qF "$DATE"$'\t'"$NEW_IMAGE"$'\t' "$REG" 2> /dev/null \
    || printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%T)" "$DATE" "$NEW_IMAGE" "$NIGHTLY_TAG" "created" >> "$REG"
}

# ------------------------------------------------------------------- the trees
trees() {
  local out rc
  out=$D/git-fetch.out
  G fetch --no-tags --quiet upstream main > "$out" 2>&1; rc=$?
  if [ "$rc" = 0 ]; then say "TREES: upstream main fetched into $GD"; else say "TREES: NOTE git fetch rc=$rc: $(tail -n 2 "$out" | tr '\n' ';' | cut -c1-160)"; fi
  G cat-file -e "$NEW_BASE^{commit}" 2>/dev/null || stop "the nightly's commit ${NEW_BASE:0:10} is not in the rig's repository after the fetch"
  if [ -e "$STOCK" ] || [ -e "$FORK" ]; then
    # a retry of the same day: only when both are exactly what this run makes (the
    # stock tree at the nightly, the fork one commit of the pre-flight diff on it)
    if [ -d "$STOCK" ] && [ -d "$FORK" ] \
       && [ "$(git -C "$STOCK" rev-parse HEAD 2>/dev/null)" = "$NEW_BASE" ] \
       && [ -z "$(git -C "$STOCK" status --porcelain 2>/dev/null)" ] \
       && [ "$(git -C "$FORK" rev-parse --abbrev-ref HEAD 2>/dev/null)" = "$BR" ] \
       && [ -z "$(git -C "$FORK" status --porcelain 2>/dev/null)" ] \
       && [ "$(git -C "$FORK" rev-parse HEAD~1 2>/dev/null)" = "$NEW_BASE" ] \
       && [ "$(git -C "$FORK" diff HEAD~1 HEAD | git patch-id --stable | cut -d' ' -f1)" \
            = "$(git patch-id --stable < "$DIFF" | cut -d' ' -f1)" ]; then
      say "TREES: reused the worktrees of the earlier run of today: stock $STOCK at ${NEW_BASE:0:10}, fork $FORK on $BR at $(git -C "$FORK" rev-parse --short=10 HEAD)"
      return 0
    fi
    stop "$STOCK or $FORK exists already and is not what this run makes"
  fi
  G worktree add --detach "$STOCK" "$NEW_BASE" > "$D/git-worktree.out" 2>&1 || stop "cannot add $STOCK: $(tail -n 2 "$D/git-worktree.out" | cut -c1-160)"
  G worktree add -b "$BR" "$FORK" "$NEW_BASE" >> "$D/git-worktree.out" 2>&1 || stop "cannot add $FORK on $BR: $(tail -n 2 "$D/git-worktree.out" | cut -c1-160)"
  git -C "$FORK" apply --index "$DIFF" >> "$D/git-worktree.out" 2>&1 || stop "the pre-flight diff does not apply to the plain base"
  git -C "$FORK" -c user.name="upstream watch" -c user.email="upstream-watch@localhost" \
    commit -q -m "The fork's increment on ${NEW_BASE:0:10}: what production's jump/develop carries beyond its base, as one commit

Made by the upstream watch ($DATE) from the pre-flight diff; the commit stays on this machine." \
    >> "$D/git-worktree.out" 2>&1 || stop "the commit of the increment failed"
  [ -z "$(git -C "$FORK" status --porcelain)" ] || stop "the fork worktree is dirty after the commit"
  [ "$(git -C "$STOCK" rev-parse HEAD)" = "$NEW_BASE" ] || stop "the stock worktree is not at the nightly"
  say "TREES ok: stock $STOCK at ${NEW_BASE:0:10}; fork $FORK on $BR at $(git -C "$FORK" rev-parse --short=10 HEAD), $(git -C "$FORK" diff --shortstat "$NEW_BASE" HEAD | sed 's/^ *//'); production's tree untouched ($(git -C "$PROD_TREE" rev-parse --short=10 HEAD), $(git -C "$PROD_TREE" status --porcelain | wc -l) changes)"
}

# ------------------------------------------------------------------ the checks
lint() {
  local rc ver
  IMG="$NEW_IMAGE" bash "$BIN/jump-lint.sh" "$FORK" "$NEW_BASE" > "$D/lint.out" 2>&1; rc=$?
  ver=$(docker run --rm --network none --entrypoint ruff "$NEW_IMAGE" --version 2>/dev/null < /dev/null | awk '{print $2}')
  # ruff's concise format prints "path:line:col: CODE …" per finding, its full one a " --> path:line:col" line
  LINT="the image's ruff ${ver:-?}: rc=$rc, $(grep -cE '^[^ ]+\.py:[0-9]+:[0-9]+: [A-Z]+[0-9]+ |^ +--> \S+:[0-9]+:[0-9]+' "$D/lint.out") finding(s), $(grep -cE '^Would reformat: |^unformatted: ' "$D/lint.out") file(s) ruff format would rewrite"
  say "LINT: $LINT"
}

config_check() {
  local rc
  # The environment the launcher gives the serving container, as far as the engine
  # config reads it: the VLLM_ entries of the running container, without CUDA
  # compatibility and the build's own. Without it the check refused a length the
  # server is allowed (VLLM_ALLOW_LONG_MAX_MODEL_LEN, 2026-12-07). Never printed;
  # the file is gone when the check is over.
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen-intel 2>/dev/null \
    | grep -E '^VLLM_[A-Z0-9_]+=' | grep -vE '^VLLM_(ENABLE_CUDA|CUDA_|BUILD_|IMAGE_TAG|USAGE)' \
    | awk 'length($0) < 120' > "$D/container.env"
  chmod 600 "$D/container.env"
  timeout 900 docker run --rm --network none --memory "$CAP" --cpus 8 --env-file "$D/container.env" \
    -v "$FORK:/src:ro" -v /home/models:/models:ro \
    -v "$YML:/extra/stack.yml:ro" -v "$BIN/jump-config-check.py:/extra/jump-config-check.py:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_TARGET_DEVICE=cpu -e CUDA_VISIBLE_DEVICES= \
    -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
    --entrypoint bash "$NEW_IMAGE" -c '
      set -e
      cp -a /src /work
      D=$(dirname "$(python3 -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
      (cd "$D" && find . -name "*.so") | while read -r f; do
        mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
      done
      cp "$D/_version.py" /work/vllm/_version.py
      cd /work; export PYTHONPATH=/work
      python3 /extra/jump-config-check.py /extra/stack.yml
    ' > "$D/config-check.raw" 2>&1 < /dev/null
  rc=$?
  rm -f "$D/container.env"
  grep -viE "$F" "$D/config-check.raw" | cut -c1-240 | tail -n 30 > "$D/config-check.out"
  rm -f "$D/config-check.raw"
  CONFIG_RC=$rc
  if [ "$rc" = 0 ]; then
    CONFIG="the production yml is accepted as it is ($(grep -E '^engine config built' "$D/config-check.out" | head -n 1 | cut -c1-120))"
  else
    # the message of the refusal: a "Value error, …" line inside a pydantic error, or the traceback's last line
    CONFIG="the production yml is refused on this base: $(grep -iE 'error' "$D/config-check.out" | grep -vE 'errors\.pydantic\.dev|validation error for' | tail -n 1 | sed 's/^ *//; s/ \[type=.*//; s/^[0-9-]*T[0-9:]*Z //; s/^Value error, //I; s/^, *//' | cut -c1-240)"
  fi
  say "CONFIG: rc=$rc: $CONFIG"
}

health_quick() { curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }

# Every 2 s while the suites run: the CT's anon pages against the PLE holder's
# guard line, and whether the server is still quiet and well. The first trip
# ends the whole set - the running container and base-trial.sh, which would
# otherwise start the next suite - and suites() reports a stop, not a verdict.
# "In use again" is a request running or waiting for 30 s, three finished in
# 30 s, or three finished in 10 minutes (someone at work sends one every few
# minutes, and would otherwise be served slowly for the rest of the hour):
# one canary request an hour is not use (the quiet gate's own rule).
watchdog() {
  local a amax p l r h busy=0 hf=0 k n30 n600 why
  local rh=()
  while [ ! -e "$D/watchdog.stop" ]; do
    a=$(anon_gib); amax=$(ple_field anon_max); [ -n "$amax" ] || amax=$AMAX
    p=$(cat "$D/anon.peak" 2>/dev/null || echo 0)
    if awk -v a="$a" -v p="$p" 'BEGIN{exit !(a>p)}'; then echo "$a" > "$D/anon.peak"; fi
    l=$(load); r=$(reqs)
    echo "$(date -u +%T) $a $amax load $l reqs $r" >> "$D/anon.log"
    why=""
    if [ "$(ple_state)" != locked ]; then
      echo "$(date -u +%T) holder state $(ple_state), anon $a" > "$D/watchdog.released"
      why="the PLE holder is no longer locked (anon $a GiB)"
    elif awk -v a="$a" -v m="$amax" -v g="$GUARD_STOP_GIB" 'BEGIN{exit !(a>=m-g)}'; then
      echo "$(date -u +%T) anon $a line $amax" >> "$D/watchdog.tripped"
      why="anon $a GiB is within $GUARD_STOP_GIB of the guard line $amax GiB"
    else
      # the request counter's last 300 samples (about 10 minutes)
      rh+=("$r"); [ "${#rh[@]}" -gt 300 ] && rh=("${rh[@]:1}")
      k=${#rh[@]}
      if [ "$l" = 0 ]; then busy=0; else busy=$((busy + 1)); fi
      n30=0; n600=0
      [ "$k" -ge 16 ] && n30=$(( r - rh[k - 16] ))
      [ "$k" -ge 285 ] && n600=$(( r - rh[k - 285] ))
      if [ "$busy" -ge 15 ] || [ "$n30" -ge 3 ] || [ "$n600" -ge 3 ]; then
        echo "$(date -u +%T) load $l, $n30 request(s) in 30 s, $n600 in 10 min" > "$D/watchdog.traffic"
        why="the server is in use again (load $l, $n30 request(s) finished in the last 30 s, $n600 in the last 10 min)"
      fi
    fi
    if [ -z "$why" ]; then
      # a server that stops answering is not loaded further (twice: one answer may be lost)
      h=$(health_quick); [ "$h" = 200 ] && hf=0 || hf=$((hf + 1))
      if [ "$hf" -ge 2 ]; then
        echo "$(date -u +%T) health $h" > "$D/watchdog.health"
        why="production's /health answers $h instead of 200 (twice in a row)"
      fi
    fi
    if [ -n "$why" ]; then
      say "SUITES: $why - the suites are stopped"
      docker ps -q --filter "ancestor=$NEW_IMAGE" | xargs -r docker kill > /dev/null 2>&1
      [ -n "${BT:-}" ] && kill -TERM "$BT" 2>/dev/null
      return 0
    fi
    sleep 2
  done
}

# the last mark base-trial.sh wrote in this run's directory, without its timestamp
last_mark() {
  local s
  s=$(ls -t "$jt"/trial-*.status 2>/dev/null | head -n 1)
  if [ -n "$s" ]; then tail -n 1 "$s" | cut -c22-220; else echo "no status from base-trial.sh"; fi
}

# base-trial.sh's stamp: its logs are <side>-<stamp>-<suite>.log in this run's directory
bt_stamp() {
  local s
  s=$(ls -t "$jt"/trial-*.status 2>/dev/null | head -n 1)
  basename "${s%.status}" | sed 's/^trial-//'
}

# The test ids that fail on the fork tree and not on the stock one, one
# "<suite> <tab> <id>" a line - the same reading of a log as base-trial.sh's own
# comparison, but every id (that one prints the first 40 of a suite). "again":
# the ids that fail in the second look's logs.
only_ids() {  # $1 = base-trial.sh's stamp, $2 = first | again
  python3 -I - "$jt/suites" "$1" "$2" <<'PY'
import re
import sys
from pathlib import Path

logs, stamp, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
names = ["parser", "core-cache", "sched", "spec", "qwen4exp", "config", "fork", "fork-interp"]


def ids(path):
    out = set()
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r"^(FAILED|ERROR) (\S+)", line)
            if m:
                out.add(m.group(2).rstrip(" -"))
    return out


for n in names:
    if mode == "again":
        failing = sorted(ids(logs / f"again-{stamp}-{n}.log"))
    else:
        failing = sorted(ids(logs / f"fork-{stamp}-{n}.log") - ids(logs / f"stock-{stamp}-{n}.log"))
    for i in failing:
        print(f"{n}\t{i}")
PY
}

# base-trial.sh in SUITES_ONLY mode under the watchdog: $1 = the file its
# output goes to, the rest = more assignments for it (the second look's
# AGAIN_ONLY). A trip of the watchdog ends the run from here: a stop, never a
# verdict. BT_STAMP is the stamp it used.
pass_bt() {
  local out=$1 rc why
  shift
  rm -f "$D/watchdog.stop" "$D/watchdog.tripped" "$D/watchdog.released" "$D/watchdog.traffic" "$D/watchdog.health"
  # In the background, and started before the watchdog: the watchdog is a copy
  # of this shell and must inherit base-trial.sh's pid to end it - its first trip
  # stops the whole set, not the one container that happens to be running.
  # Through env: an assignment that comes out of "$@" is not one to bash, which
  # would look for a command of that name.
  env SUITES_ONLY=1 PARALLEL=0 J=$jt S=$BIN STOCK=$STOCK NEW_BASE=$NEW_BASE NEW_IMAGE="$NEW_IMAGE" NEW_FORK="$FORK" \
    MEM="$CAP" IMG="$NEW_IMAGE" "$@" bash "$BIN/base-trial.sh" > "$out" 2>&1 &
  BT=$!
  watchdog &
  WATCHDOG=$!
  wait "$BT"
  rc=$?
  BT=""
  touch "$D/watchdog.stop"
  wait "$WATCHDOG" 2>/dev/null
  WATCHDOG=""
  SUITES_RC=$rc
  SUITES_MIN=$(( ($(date +%s) - T0S) / 60 ))
  SUITES_PEAK=$(cat "$D/anon.peak" 2>/dev/null || echo "$ANON0")
  why=""
  [ -e "$D/watchdog.released" ] && why="the PLE holder released its lock during the suites (anon peak $SUITES_PEAK GiB of the line $AMAX; the table now $(ple_pct), the holder $(ple_state))"
  [ -e "$D/watchdog.tripped" ] && why="anon came within $GUARD_STOP_GIB GiB of the PLE guard line (peak $SUITES_PEAK GiB of $AMAX)"
  [ -e "$D/watchdog.traffic" ] && why="the server was in use again"
  [ -e "$D/watchdog.health" ] && why="production's /health stopped answering 200"
  if [ -n "$why" ]; then
    # an infrastructure stop, not a verdict about the port: the pull stays pending
    say "MEASURES (a stop after $SUITES_MIN min of suites): anon start $ANON0, peak $SUITES_PEAK, end $(anon_gib) GiB of the line $AMAX; PLE $PLE0 -> $(ple_pct) ($(ple_state)); restarts $(docker inspect -f '{{.RestartCount}}' qwen-intel), health $(health); the PLE holder took its lock again $(relocks_since "$T_RUN") time(s) during the run"
    stop "the suites are stopped after $SUITES_MIN min, not judged: $why; base-trial.sh rc=$rc, its last mark: $(last_mark)"
  fi
  BT_STAMP=$(bt_stamp)
  return $rc
}

suites() {
  local rc cmp name side f why jt sum bad first n a i suites flaky broken res
  say "SUITES: the CPU suites of base-trial.sh, stock then fork, one container at a time (cap $CAP, cpus ${CPUS:-10}); the watchdog is on: the PLE guard line, the server quiet, production's health"
  rm -f "$D/watchdog.stop" "$D/watchdog.tripped" "$D/watchdog.released" "$D/watchdog.traffic" "$D/watchdog.health" "$D/anon.peak" "$D/anon.log"
  echo "$ANON0" > "$D/anon.peak"
  # Its own directory per run: an earlier run of the day left its half-written logs there.
  jt=$D/base-trial/$(date -u +%Y%m%dT%H%M%SZ)
  T0S=$(date +%s)
  # The suites of a day are resumable: what an earlier run of the day finished
  # on the same image and the same two trees is taken as it is, and only the
  # missing suites run - a run the server's traffic stopped goes on from where
  # it stopped. The day's marker (runs/nd/watch/<date>/base) is written after
  # the trees are made; a day that changed its base resumes nothing.
  RESUME=""
  if [ -f "$D/base" ] && [ "$(cat "$D/base")" = "$NEW_IMAGE $(git -C "$STOCK" rev-parse HEAD) $(git -C "$FORK" rev-parse HEAD)" ]; then
    RESUME="RESUME_DIR=$D/base-trial"
    say "SUITES: the suites an earlier run of today finished are taken as they are (the image and both trees are the same); only the missing ones run"
  fi
  pass_bt "$D/base-trial.out" $RESUME
  SUITES_RESUMED=$(cat "$jt"/suites/*-summary.txt 2>/dev/null | grep -c ' resumed :: ')
  RESUMENOTE=""; [ "$SUITES_RESUMED" -gt 0 ] && RESUMENOTE=" $SUITES_RESUMED suite(s) taken from an earlier run of today;"
  SUITES_LAST=$(last_mark)
  cmp=$(ls -t "$jt"/suites/compare-*.txt 2>/dev/null | head -n 1)
  if [ -z "$cmp" ]; then
    # nothing ran: an infrastructure stop of base-trial.sh, not a verdict about the port
    stop "the CPU suites did not run: $SUITES_LAST"
  fi
  # pytest's own last line, undecorated with -q and with the wall clock in
  # brackets: "18 failed, 291 passed, 127 skipped in 362.29s (0:06:02)", or "no
  # tests ran in 0.00s" (the logs of the 2026-12-05 trial)
  sum='^(=+ )?([0-9]+ [a-z]+.* |no tests ran )?in [0-9.]+s( \(0:?[0-9:]+\))?( =+)?$'
  bad='^(=+ )?no tests ran|Interrupted:|INTERNALERROR|ImportError while loading test module|ERROR: (file or directory )?not found'
  SUITES_TOTAL=$(tail -n 1 "$cmp" | grep -oE '[0-9]+' | tail -n 1)
  SUITES_NEW=$(grep -E '^ +NEW ' "$cmp" | awk '{print $2}' | head -n 8 | tr '\n' ' ')
  for side in stock fork; do
    for f in "$jt"/suites/$side-*.log; do
      [ -f "$f" ] || continue
      # <side>-<stamp>-<suite>.log: two fields off, the stamp has no hyphen in it
      name=$(basename "$f" .log); name=${name#*-}; name=${name#*-}
      if grep -qE "$sum" "$f" && ! grep -qE "$bad" "$f"; then continue; fi
      # the fork's own tests are not in the stock tree: its two suites there have
      # nothing, or not everything, to run (2026-12-05: "no tests ran", "file or
      # directory not found") - said in the report, not counted against the port
      if [ "$side" = stock ] && [[ "$name" == fork* ]] && grep -qE "$sum" "$f" \
         && ! grep -qE 'Interrupted:|INTERNALERROR|ImportError while loading test module' "$f"; then
        SUITES_NOTE="$SUITES_NOTE $side/$name"
        continue
      fi
      SUITES_NOTRUN="$SUITES_NOTRUN $side/$name"
    done
  done
  # The second look. A failure that does not repeat is not the port's: on
  # 2026-12-05 the parser suite had 10 ids failing on the candidate tree only,
  # and 0 when it was run again. Every suite with such ids is run once more on
  # the fork tree, and only the ids that fail again count.
  first=$D/ids-first.txt
  only_ids "$BT_STAMP" first > "$first"
  n=$(wc -l < "$first")
  if [ "$n" != 0 ]; then
    suites=$(cut -f1 "$first" | sort -u | paste -sd'|' -)
    say "SUITES: $n test id(s) fail on the fork tree and not on the stock one, in: $(cut -f1 "$first" | sort -u | paste -sd' ' -) - run once more there (base-trial.sh AGAIN_ONLY)"
    pass_bt "$D/base-trial-again.out" "AGAIN_ONLY=^($suites)$"
    only_ids "$BT_STAMP" again > "$D/ids-again.txt"
    # counted per suite entry (a test file collected by two suites is two) and
    # per test: the 2026-12-07 run had 8 entries and 4 tests
    : > "$D/ids-repro.txt"
    while IFS=$'\t' read -r a i; do
      f="$jt/suites/again-$BT_STAMP-$a.log"
      if [ ! -f "$f" ] || ! grep -qE "$sum" "$f" || grep -qE "$bad" "$f"; then
        # the second run of this suite did not finish: its ids stay counted
        case " $SUITES_NOTRUN " in *" again/$a "*) ;; *) SUITES_NOTRUN="$SUITES_NOTRUN again/$a" ;; esac
        SUITES_RUNS=$((SUITES_RUNS + 1)); echo "$i" >> "$D/ids-repro.txt"
      elif grep -qxF -- "${a}"$'\t'"${i}" "$D/ids-again.txt"; then
        SUITES_RUNS=$((SUITES_RUNS + 1)); echo "$i" >> "$D/ids-repro.txt"
      else
        SUITES_FLAKY=$((SUITES_FLAKY + 1))
      fi
    done < "$first"
    sort -u "$D/ids-repro.txt" > "$D/ids-repro.sorted"
    SUITES_TOTAL=$(wc -l < "$D/ids-repro.sorted")
    SUITES_NEW=$(head -n 8 "$D/ids-repro.sorted" | tr '\n' ' ')
    SUITES_FLAKYNOTE=""; [ "$SUITES_FLAKY" -gt 0 ] && SUITES_FLAKYNOTE="; $SUITES_FLAKY did not repeat on the second run"
    RUNSNOTE="; $SUITES_RUNS of the $n suite entries failing again on the second run"
    say "SUITES: the second look: $SUITES_RUNS of the $n suite entries fail again ($SUITES_TOTAL test(s)), $SUITES_FLAKY did not"
  else
    RUNSNOTE=""
  fi
  say "SUITES done in $SUITES_MIN min:${RESUMENOTE:-} failing ids only on the fork: $SUITES_TOTAL test(s) (${SUITES_NEW:-none listed})${RUNSNOTE}${SUITES_FLAKYNOTE:-}; suites with a missing or broken run:${SUITES_NOTRUN:- none};${SUITES_NOTE:+ on the stock tree, as expected (the tests of the fork are not all there):$SUITES_NOTE;} anon peak $SUITES_PEAK GiB of the line $AMAX (start $ANON0); the guard never reached, the server quiet and well throughout; the comparison: $cmp"
}
warm() {
  local rc t0
  t0=$(date +%s)
  IMG="$NEW_IMAGE" MEM="$CAP" X=$D/warm/extra LOGDIR=$D/warm bash "$BIN/qsa_warmcheck.sh" "$FORK" "$GPU" > "$D/warm.out" 2>&1; rc=$?
  WARM_RC=$rc
  say "WARM: rc=$rc in $(( $(date +%s) - t0 )) s on GPU $GPU: $(grep -E '^WARMCHECK' "$D/warm.out" | tail -n 1 | cut -c1-200)$( [ "$rc" = 0 ] || echo "; $(tail -n 3 "$D/warm.out" | tr '\n' ';' | cut -c1-240)")"
}

# ---------------------------------------------------------------- the retention
retention() {
  local newest keep ts d img nt state t del_n del_w gone line w
  newest=$(awk -F'\t' '$5 ~ /^tested:/ {print $1}' "$REG" 2>/dev/null | sort | tail -n 1)
  [ -n "$newest" ] || { say "RETENTION: nothing to do (no tested candidate in the registry yet)"; return 0; }
  del_n=0; del_w=0
  # the tags the kept records (the newest tested one and what came after) still name
  keep=$(awk -F'\t' -v n="$newest" '$1 >= n {print $3; print $4}' "$REG" | sort -u)
  while IFS=$'\t' read -r ts d img nt state; do
    [ "$ts" \< "$newest" ] || continue
    [ "$d" != "$DATE" ] || continue
    gone=0
    for t in "$img" "$nt"; do
      case "$t" in ""|-) continue ;; esac
      # only what this watch made, and only by its own names
      case "$t" in
        vllm-jump-test:[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;;
        vllm-jump-test:watch-selftest-*|vllm/vllm-openai:nightly-[0-9a-f]*) ;;
        *) say "RETENTION: $t is not a name this watch gives - left alone"; continue ;;
      esac
      echo "$keep" | grep -qxF -- "$t" && continue          # a kept record still needs it
      if [ "$t" = "$(serving_image)" ]; then say "RETENTION: $t is the serving image - left alone"; continue; fi
      if docker ps -a --format '{{.Image}}' | grep -qxF -- "$t"; then say "RETENTION: $t is in use by a container - left alone"; continue; fi
      line=$(grep -rlF -- "$t" "$RUN"/*.sh "$RUN/configs" "$RUN"/runs/nd/*.sh "$RUN/runs/nd/fix" "$RUN/runs/nd/pub" \
             "$RUN/runs/jump-next/scripts" 2>/dev/null < /dev/null | head -n 3 | tr '\n' ' ')
      if [ -n "$line" ]; then say "RETENTION: $t is named by $line- left alone"; continue; fi
      docker image inspect "$t" > /dev/null 2>&1 < /dev/null || continue
      if docker image rm "$t" >> "$D/retention.log" 2>&1 < /dev/null; then
        del_n=$((del_n + 1)); gone=1
        say "RETENTION: removed the image $t (candidate $d)"
      else
        say "RETENTION: docker image rm $t failed: $(tail -n 2 "$D/retention.log" | tr '\n' ';' | cut -c1-160)"
      fi
    done
    # a candidate whose image is gone takes its worktrees and its branch
    case "$d" in
      [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]) ;;
      *) continue ;;
    esac
    [ "$gone" = 1 ] || continue
    for w in "$SRC/watch-$d-stock" "$SRC/watch-$d-fork"; do
      [ -d "$w" ] || continue
      G worktree remove --force "$w" > /dev/null 2>&1 < /dev/null && del_w=$((del_w + 1)) && say "RETENTION: removed the worktree $w"
    done
    if G rev-parse -q --verify "refs/heads/jump/watch-$d" > /dev/null 2>&1 < /dev/null; then
      G branch -D "jump/watch-$d" > /dev/null 2>&1 < /dev/null && say "RETENTION: removed the branch jump/watch-$d"
    fi
  done < "$REG"
  say "RETENTION done: $del_n image tag(s), $del_w worktree(s) removed; $(serving_image) serves as before"
}

retention_test() {
  local t=vllm-jump-test:watch-selftest-$DATE before
  docker tag hello-world:latest "$t" > /dev/null 2>&1 || stop "RETENTION TEST: cannot tag hello-world"
  # two registry lines: an old candidate that names the throwaway tag, and a newer tested one
  printf '2000-01-01T00:00:00\tselftest-%s\t%s\t-\ttested:ok\n%s\tselftest-new-%s\tvllm-jump-test:ffffffff\t-\ttested:ok\n' \
    "$DATE" "$t" "$(date -u +%FT%T)" "$DATE" >> "$REG"
  before=$(serving_image)
  retention
  if docker image inspect "$t" > /dev/null 2>&1; then stop "RETENTION TEST: $t is still there"
  elif ! docker image inspect hello-world:latest > /dev/null 2>&1; then stop "RETENTION TEST: hello-world:latest is gone"
  elif [ "$(serving_image)" != "$before" ] || ! docker image inspect "$before" > /dev/null 2>&1; then stop "RETENTION TEST: the serving image is not what it was"
  else
    grep -vF -- "$t" "$REG" | grep -v "selftest-new-$DATE" > "$REG.tmp"; mv "$REG.tmp" "$REG"
    say "RETENTION TEST ok: the throwaway tag was removed by the code path the retention uses; hello-world, the serving image and every launcher untouched"
    DONE=1
    say "WATCH DONE: RETENTION TEST OK"
  fi
}

the_plan() {
  cat >&3 <<EOF
PLAN (nothing of it is done with DRY=1):
  image   the nightly $NIGHTLY_TAG -> $D/oci (oci-fetch, tar, docker load); the test image $NEW_IMAGE from $BIN/jump-test.Dockerfile
  trees   git dir $GD ; stock $STOCK ; fork $FORK on $BR (the pre-flight diff as one commit)
  checks  ruff (jump-lint.sh) ; the production yml (jump-config-check.py, cap $CAP) ; the CPU suites stock then fork, one at a time (cap $CAP; the watchdog: the PLE guard line, the server quiet, production's health; the second look at ids that fail on the fork tree only) ; the QSA warm check on GPU $GPU
  after   a registry line, the results tarball $W/$DATE-results.tgz, the retention only under $RETAIN_BELOW_GB GiB free (now $(free_gb) GiB)
EOF
}

# ------------------------------------------------------------------------ main
T_RUN=$(date -u +%FT%R)
say "WATCH START $DATE: base ${NEW_BASE:-?}, image ${NEW_IMAGE:-?}, bin $BIN, dry=$DRY, pid $$"
if [ "${RETENTION_TEST:-0}" = 1 ]; then
  retention_test
  exit 0
fi
preconditions
if [ "$DRY" = 1 ]; then
  say "DRY: the preconditions hold; the plan follows"
  the_plan
  DONE=1
  say "WATCH DONE: DRY (nothing made)"
  exit 0
fi

image
trees
echo "$NEW_IMAGE $(git -C "$STOCK" rev-parse HEAD) $(git -C "$FORK" rev-parse HEAD)" > "$D/base"
lint
config_check
suites
warm

FAILS=""
[ "$SUITES_TOTAL" != 0 ] && FAILS="$FAILS ${SUITES_TOTAL:-?} failing test id(s) only on the fork: ${SUITES_NEW:-see the comparison};"
[ -n "$SUITES_NOTRUN" ] && FAILS="$FAILS suites with a missing or broken run:$SUITES_NOTRUN;"
  [ "$SUITES_RC" != 0 ] && FAILS="$FAILS base-trial.sh rc=$SUITES_RC ($SUITES_LAST);"
  [ "${SUITES_FLAKY:-0}" -gt 0 ] && NOTE="$NOTE NOTE $SUITES_FLAKY test id(s) failed on the fork tree only once and did not fail again on the second run;"
  [ "$WARM_RC" != 0 ] && FAILS="$FAILS the QSA warm check failed;"
[ "$(ple_state)" = locked ] || FAILS="$FAILS the PLE table is not locked at the end ($(ple_state));"
[ "$(serving_image)" = "$PROD_IMAGE" ] && [ "$(code)" = 200 ] || FAILS="$FAILS production is not serving as before;"
[ -z "$(git -C "$PROD_TREE" status --porcelain)" ] && [ "$(git -C "$PROD_TREE" rev-parse --short=10 HEAD)" = "$PROD_HEAD" ] \
  || FAILS="$FAILS production's tree is not what it was;"
PLE1=$(ple_pct)
say "MEASURES: anon start $ANON0, peak $(cat "$D/anon.peak" 2>/dev/null || echo "$ANON0"), end $(anon_gib) GiB of the line $AMAX; PLE $PLE0 -> $PLE1; free $(free_gb) GiB (was $FREE0); restarts $(docker inspect -f '{{.RestartCount}}' qwen-intel), health $(health); the PLE holder took its lock again $(relocks_since "$T_RUN") time(s) during the run; lint $LINT; config rc=$CONFIG_RC"
NOTE=""
[ "$CONFIG_RC" != 0 ] && NOTE="$NOTE NOTE $CONFIG;"
[ -n "$SUITES_NOTE" ] && NOTE="$NOTE NOTE on the stock tree, as expected, without all the fork's tests:$SUITES_NOTE;"
if [ -n "$FAILS" ]; then
  VERDICT="FAILED:${FAILS%;}$NOTE"
else
  VERDICT="PREP AVAILABLE: base ${NEW_BASE:0:10} is on the rig as $NEW_IMAGE with the trees $STOCK and $FORK ($BR), $SUITES_MIN min of suites, nothing of production touched - a server-down trial needs the user's word.$NOTE"
fi
printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%T)" "$DATE" "$NEW_IMAGE" "$NIGHTLY_TAG" "tested:$([ -n "$FAILS" ] && echo failed || echo ok)" >> "$REG"
[ "$(free_gb)" -lt "$RETAIN_BELOW_GB" ] && retention
if tar czf "$W/$DATE-results.tgz" -C "$W" --exclude="$DATE/oci" --exclude="$DATE/test-image" "$DATE" "$DATE.status" registry.txt 2>>"$LOG" < /dev/null; then
  say "RESULTS: $W/$DATE-results.tgz ($(du -h "$W/$DATE-results.tgz" | cut -f1))"
else
  say "RESULTS: the tarball could not be made; the files are in $D"
fi
DONE=1
say "WATCH DONE: $VERDICT"
