#!/bin/bash
# prod-refs.sh - the references of a trial window's readings: the window's
# four probes (retention, hermes, interleave, hermes-raw) on the production
# that serves, written beside the candidate's as prod-<name>.out.
#
#   scripts/prod-refs.sh <trial directory> [yml]
#
# The window (scripts/trial-window.sh) runs it right after its own restore,
# and so does scripts/second-boot.sh; by hand it is one command after any
# restore. A candidate's reading without its reference is one number: on
# 2026-12-10 the Hermes probe gave 57 : 57 on the candidate, and only the
# same probe on production (86 : 34) said what that was.
# env: PROD_IMAGE   when set, the serving container must run it
#      PROBES_DIR   default runs/jump-next/scripts/probes
#      ENV_FILE     default /root/.qwen38fn_env (QWEN38FN_API_KEY); read
#                   when it exists
#      BUDGET       seconds from the start after which the later probes are
#                   skipped (600)
# Nothing but requests is sent: the config, the container and the trees are
# not touched. A failed probe is reported; the others still run. The log is
# <trial directory>/prod-refs.log.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${1:?set the output directory}
YML=${2:-${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}}
P=${PROBES_DIR:-$RUN/runs/jump-next/scripts/probes}
ENV_FILE=${ENV_FILE:-/root/.qwen38fn_env}
BUDGET=${BUDGET:-600}
LOG=$D/prod-refs.log
umask 077
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
[ -d "$D" ] || { echo "ABORT: missing directory $D"; exit 1; }
[ -d "$P" ] || { say "ABORT: missing probes directory $P"; exit 1; }
# shellcheck disable=SC1090
[ -f "$ENV_FILE" ] && . "$ENV_FILE"
export QWEN38FN_API_KEY=${QWEN38FN_API_KEY:-}
[ "$(health)" = 200 ] || { say "ABORT: production is not serving: the references are not taken"; exit 1; }
[ -z "${PROD_IMAGE:-}" ] || [ "$(image)" = "$PROD_IMAGE" ] || { say "ABORT: the serving container is on $(image), not on $PROD_IMAGE"; exit 1; }
START=$(date +%s)
say "the references on production: image $(image)"
probe() {  # $1 = name, rest = the command
  local n=$1; shift; local t rc
  if [ $(( $(date +%s) - START )) -ge "$BUDGET" ]; then say "probe $n skipped: the budget is over"; return; fi
  t=$(date +%s)
  ( "$@" ) > "$D/prod-$n.raw" 2>&1 < /dev/null; rc=$?
  /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' "$D/prod-$n.raw" | cut -c1-220 > "$D/prod-$n.out"
  rm -f "$D/prod-$n.raw"
  say "probe $n rc=$rc in $(( $(date +%s) - t )) s -> prod-$n.out"
}
probe retention env YML="$YML" bash "$P/retention-branch.sh" prod-ref
probe hermes bash "$P/hermes-probe.sh" 120 120
probe interleave bash "$P/interleave-probe.sh" prod 11
probe hermes-raw bash "$P/hermes-raw.sh" prod 200
say "the references are taken in $(( $(date +%s) - START )) s"
