#!/bin/bash
# upstream-run.sh - the "pull" of the upstream watch, from the workstation: the
# tick's verdict read, the local pre-flight, the scripts and the diff taken to
# the rig, upstream-prep.sh started there detached, its marks followed to the
# end, the results brought back, the state told how it went.
# Nothing of it touches production: the prep's own preconditions say so first,
# and a run that fails one of them stops before making anything.
# usage
#   upstream-run.sh               pull what the tick asks for and follow it to the end (about 1.5 h)
#   upstream-run.sh --no-wait     the same, but return once it is started
#   upstream-run.sh --force       pull whatever the rule says (the dry run must still be clean)
#   upstream-run.sh --diff <patch>
#                                 a port resolved by hand (the tick says port-by-hand): the
#                                 patch, the fork's increment made on the nightly the state
#                                 file holds, goes through the same prep on the rig; the
#                                 rule, the dry run and the automatic pre-flight are not
#                                 asked - the patch's own py_compile, ruff and secrets scan
#                                 are whoever resolved it (2026-12-09: 2ef14f90f0);
#                                 NEW_BASE=<commit> names the nightly the patch was made on
#                                 when the state file holds another one (a port made right
#                                 after a nightly came out, before the next tick saw it)
#   upstream-run.sh --dry         the prep's dry run on the rig: its preconditions and its plan, nothing made
#   upstream-run.sh --retention-test
#                                 a rehearsal of the retention on a throwaway tag on the rig, nothing else
#   upstream-run.sh --learn-prod  write what production looks like now into rig.conf (after a switch)
# exit status: 0 the run ended in WATCH DONE; 2 usage or a stale rig.conf;
# 3 nothing to pull; 4 the pre-flight is not ready; 5 the run stopped or ended
# before the end.
#
# What production must look like (its image, the launcher and the yml, the
# fork tree's head) is in UPSTREAM_WATCH_DIR/rig.conf, read from the rig by
# --learn-prod (and the first time). The image and the launcher are checked
# against this repository: the image tag is the launcher's default, and the
# launcher's sha256 must be the repository's copy of it.
# The scripts and the diff go to runs/nd/watch/bin/<stamp>/ on the rig, a new
# directory every time: nothing running is ever pushed over.
set -euo pipefail
R=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
WD=${UPSTREAM_WATCH_DIR:-$HOME/Projects/vllm/upstream-watch}
CT=$R/scripts/ct.sh
F='api[_-]?key|secret|password|bearer'
RW=/root/qwen38fn/runs/nd/watch
mode=${1:-run}
case "$mode" in run|--no-wait|--force|--dry|--diff|--retention-test|--learn-prod) ;; *) sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;; esac
if [ "$mode" = --diff ]; then
  PATCH=${2:-}
  [ -f "$PATCH" ] && [ -s "$PATCH" ] && [ $# -le 2 ] || { echo "upstream-run.sh: --diff <patch>: the patch of the hand port (not '${PATCH:-unset}')" >&2; exit 2; }
  PATCH=$(readlink -f "$PATCH")
else
  [ $# -le 1 ] || { echo "upstream-run.sh: one option at a time" >&2; exit 2; }
fi
mkdir -p "$WD/outgoing" "$WD/runs"

# what may carry a secret is filtered; a value of 40 characters or more that is
# not a commit (the key has 48) shows as <token>, a 40-hex commit as <sha40>
filter() { grep -viE "$F" | sed -E 's/\b[0-9a-f]{40}\b/<sha40>/g; s/[0-9A-Za-z._-]{40,}/<token>/g' || true; }
rig() {  # one shell line in the CT, its output filtered, the CT's exit status kept
  local out rc
  out=$(bash "$CT" exec "$@" 2>&1); rc=$?
  printf '%s\n' "$out" | filter
  return $rc
}

learn_prod() {  # what production looks like now, read on the rig, into rig.conf
  local out img l y h d cmd
  read -r -d '' cmd <<'EOF' || true
echo "PROD_IMAGE=$(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null)"
for f in /root/qwen38fn/run-qwen38fn-jump.sh /root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml; do
  echo "sha $(sha256sum "$f" | cut -c1-16) $f"
done
echo "PROD_HEAD=$(git -C /root/src/vllm-jump/develop-next rev-parse --short=10 HEAD 2>/dev/null) dirty=$(git -C /root/src/vllm-jump/develop-next status --porcelain | wc -l)"
EOF
  out=$(rig "$cmd")
  img=$(sed -n 's/^PROD_IMAGE=//p' <<<"$out")
  l=$(awk '/run-qwen38fn-jump.sh$/ && $1 == "sha" {print $2}' <<<"$out")
  y=$(awk '/jump-1m-fp8-ssmbf16-mtp4-ngram.yml$/ && $1 == "sha" {print $2}' <<<"$out")
  h=$(sed -n 's/^PROD_HEAD=\([^ ]*\).*/\1/p' <<<"$out")
  d=$(sed -n 's/.*dirty=//p' <<<"$out")
  if [ -z "$img" ] || [ -z "$l" ] || [ -z "$y" ] || [ -z "$h" ]; then
    echo "upstream-run.sh: cannot read production's state on the rig:" >&2; printf '%s\n' "$out" >&2; return 1
  fi
  [ "$d" = 0 ] || { echo "upstream-run.sh: the fork tree on the rig is dirty ($d changes): not learning that" >&2; return 1; }
  { echo "PROD_IMAGE=$img"; echo "PROD_LAUNCH_SHA16=$l"; echo "PROD_YML_SHA16=$y"; echo "PROD_HEAD=$h"; } > "$WD/rig.conf.tmp"
  mv "$WD/rig.conf.tmp" "$WD/rig.conf"
  echo "rig.conf written from the rig: image $img, launcher $l, yml $y, tree $h"
}

if [ "$mode" = --learn-prod ]; then learn_prod; exit $?; fi
if [ ! -f "$WD/rig.conf" ]; then echo "no rig.conf yet: reading what production looks like"; learn_prod; fi
# shellcheck disable=SC1090
. "$WD/rig.conf"
L=$R/scripts/run-qwen38fn-jump.sh
WANT_IMAGE=$(sed -n 's/^IMAGE=\${IMAGE:-\(.*\)}$/\1/p' "$L" | head -n 1)
[ "$PROD_IMAGE" = "$WANT_IMAGE" ] || { echo "upstream-run.sh: rig.conf has the serving image $PROD_IMAGE, the launcher's default is $WANT_IMAGE (run --learn-prod after a switch)" >&2; exit 2; }
[ "$PROD_LAUNCH_SHA16" = "$(sha256sum "$L" | cut -c1-16)" ] || { echo "upstream-run.sh: the rig's launcher (rig.conf: $PROD_LAUNCH_SHA16) is not the repository's copy" >&2; exit 2; }
DATE=$(date -u +%Y%m%d)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
BINFILES=(scripts/upstream-prep.sh scripts/base-trial.sh scripts/jump-test.sh scripts/jump-lint.sh
          scripts/jump-config-check.py scripts/oci-fetch.py scripts/tree_run.sh scripts/qsa_warmcheck.sh
          scripts/qsa_warmcheck.py docker/jump-test.Dockerfile
          scripts/jump-deepcheck.sh scripts/deep-logprob.sh)   # the last two: base-trial.sh's preflight asks for them

push_bin() {  # the scripts into runs/nd/watch/bin/<stamp>/ (a new directory), the diff beside them
  local t=$WD/outgoing/$STAMP.tgz mine theirs
  tar czf "$t" -C "$R" "${BINFILES[@]}"
  bash "$CT" push "$t" "$RW/incoming/$STAMP.tgz"
  rig "mkdir -p $RW/incoming $RW/bin/$STAMP && tar xzf $RW/incoming/$STAMP.tgz -C $RW/bin/$STAMP --strip-components=1 && rm -f $RW/incoming/$STAMP.tgz"
  bash "$CT" push "$1" "$RW/bin/$STAMP/on-main.diff"
  mine=$(cd "$R" && for f in "${BINFILES[@]}"; do sha256sum "$f" | awk -v n="$(basename "$f")" '{print substr($1,1,16), n}'; done | sort)
  theirs=$(rig "cd $RW/bin/$STAMP && sha256sum ${BINFILES[*]##*/} | awk '{print substr(\$1,1,16), \$2}' | sort") \
    || { echo "upstream-run.sh: cannot read the digests on the rig" >&2; exit 2; }
  if [ "$mine" != "$theirs" ]; then
    { echo "upstream-run.sh: what arrived on the rig is not what was sent"; echo "-- sent:"; printf '%s\n' "$mine"; echo "-- arrived:"; printf '%s\n' "$theirs"; } >&2
    exit 2
  fi
  echo "on the rig: $RW/bin/$STAMP/ ($(( $(wc -l <<<"$mine") )) scripts, digests equal) and on-main.diff ($(wc -c < "$1") bytes)"
}

pending_sha() { python3 -I -c 'import json,sys; s=json.load(open(sys.argv[1])); print((s.get("pending") or s.get("nightly") or {}).get("sha",""))' "$WD/state.json"; }

# ------------------------------------------------------ --dry and --retention-test
if [ "$mode" = --dry ] || [ "$mode" = --retention-test ]; then
  if [ "$mode" = --retention-test ]; then
    : > "$WD/outgoing/empty.diff"
    push_bin "$WD/outgoing/empty.diff"
    rig "DATE=$DATE RETENTION_TEST=1 bash $RW/bin/$STAMP/upstream-prep.sh; echo rc=\$?"
    exit 0
  fi
  NEW_BASE=$(pending_sha)
  [ -n "$NEW_BASE" ] || { echo "upstream-run.sh: no nightly in the state: run scripts/upstream-check.py first" >&2; exit 2; }
  python3 -I "$R/scripts/upstream-check.py" --preflight > "$WD/outgoing/$STAMP.preflight" 2>&1 \
    || { filter < "$WD/outgoing/$STAMP.preflight" | tail -n 20; echo "the pre-flight is not ready"; exit 4; }
  push_bin "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["diff"])' "$WD/outgoing/$STAMP.preflight")"
  rig "NEW_BASE=$NEW_BASE NEW_IMAGE=vllm-jump-test:${NEW_BASE:0:8} DIFF=$RW/bin/$STAMP/on-main.diff PROD_IMAGE=$PROD_IMAGE PROD_LAUNCH_SHA16=$PROD_LAUNCH_SHA16 PROD_YML_SHA16=$PROD_YML_SHA16 PROD_HEAD=$PROD_HEAD DATE=$DATE IDLE_WAIT_MIN=0 DRY=1 bash $RW/bin/$STAMP/upstream-prep.sh; echo rc=\$?"
  exit 0
fi

# ------------------------------------------------------------- a port by hand
if [ "$mode" = --diff ]; then
  NEW_BASE=${NEW_BASE:-$(pending_sha)}   # the state file's nightly, or the one named
  [[ "$NEW_BASE" =~ ^[0-9a-f]{40}$ ]] || { echo "upstream-run.sh: no nightly in the state file: run scripts/upstream-check.py first" >&2; exit 2; }
  read -r NF NP NM < <(git apply --numstat "$PATCH" | awk '{f++; if ($1 != "-") p += $1; if ($2 != "-") m += $2} END {print f, p, m}')
  echo "hand port: $PATCH on ${NEW_BASE:0:10}: $NF files, +$NP/-$NM; the rule, the dry run and the automatic pre-flight are not asked"
  DIFF=$PATCH
else
# ------------------------------------------------------------------ the verdict
python3 -I "$R/scripts/upstream-check.py" --json > "$WD/outgoing/$STAMP.tick" 2>&1 || { filter < "$WD/outgoing/$STAMP.tick" | tail -n 20; exit 4; }
grep -v '^{' "$WD/outgoing/$STAMP.tick" | filter | grep -E '^(main |[0-9]+ commits|fork files|watch-list|dry run|VERDICT)' || true
eval "$(grep '^{' "$WD/outgoing/$STAMP.tick" | tail -n 1 | python3 -I -c '
import json, shlex, sys
d = json.loads(sys.stdin.read()); dr = d.get("dry_run") or {}
for k, v in (("VERDICT", d["verdict"]), ("REASON", d["reason"]), ("NEW_BASE", d["nightly"]["sha"]),
             ("DRY_OK", "yes" if dr.get("clean") or dr.get("known_kind") or dr.get("hand_port") else "no")):
    print(f"{k}={shlex.quote(str(v))}")')"
if [ "$VERDICT" != pull ]; then
  if [ "$mode" != --force ] || [ "$DRY_OK" != yes ]; then echo "nothing to pull: $VERDICT - $REASON"; exit 3; fi
  echo "--force: the rule says $VERDICT ($REASON); the dry run is clean: pulling anyway"
fi
[ "$DRY_OK" = yes ] || { echo "the dry run is not clean: $REASON"; exit 4; }

# --------------------------------------------------------------- the pre-flight
python3 -I "$R/scripts/upstream-check.py" --preflight > "$WD/outgoing/$STAMP.preflight" 2>&1 \
  || { filter < "$WD/outgoing/$STAMP.preflight" | tail -n 30; echo "the pre-flight is not ready (its output above)"; exit 4; }
DIFF=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["diff"])' "$WD/outgoing/$STAMP.preflight")
python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print("pre-flight: %d files, +%d/-%d; py_compile %d/%d; ruff %s: %d findings (%d in stock files); format would rewrite %d; secrets %d" % (d["files"], d["plus"], d["minus"], d["py_files"] - len(d["py_compile_broken"]), d["py_files"], d["ruff_version"], d["ruff_findings"], len(d["ruff_stock_files_with_findings"]), d["ruff_format_would_rewrite"], len(d["secrets"])))' "$WD/outgoing/$STAMP.preflight"
fi

# ------------------------------------------------------------------ to the rig
push_bin "$DIFF"
# A run of this base that ended by itself - its follower died, the workstation was
# closed - is not started again: its last mark is taken as the outcome.
DONE_ALREADY=""
prior=$(rig "tail -n 1 $RW/$DATE.status 2>/dev/null; head -n 1 $RW/$DATE.status 2>/dev/null" || true)
# (a dry run or a rehearsal of the retention is not a verdict about the base)
case "$(printf '%s\n' "$prior" | head -n 1)" in
  *"WATCH DONE: PREP AVAILABLE"*|*"WATCH DONE: FAILED"*)
    case "$(printf '%s\n' "$prior" | tail -n 1)" in
      *"image vllm-jump-test:${NEW_BASE:0:8},"*) DONE_ALREADY=$(printf '%s\n' "$prior" | head -n 1) ;;
    esac ;;
esac
if [ -n "$DONE_ALREADY" ]; then
  echo "the rig already holds a finished run of this base (its follower did not get to the end): not started again"
else
cat > "$WD/outgoing/$STAMP.launch.sh" <<EOF
#!/bin/bash
# the upstream watch's launch of $STAMP (made by scripts/upstream-run.sh on the workstation)
export NEW_BASE=$NEW_BASE
export NEW_IMAGE=vllm-jump-test:${NEW_BASE:0:8}
export DIFF=$RW/bin/$STAMP/on-main.diff
export PROD_IMAGE=$PROD_IMAGE PROD_LAUNCH_SHA16=$PROD_LAUNCH_SHA16 PROD_YML_SHA16=$PROD_YML_SHA16 PROD_HEAD=$PROD_HEAD
export DATE=$DATE
exec bash $RW/bin/$STAMP/upstream-prep.sh
EOF
bash "$CT" push "$WD/outgoing/$STAMP.launch.sh" "$RW/$DATE.launch.sh"
bash "$CT" launch "$RW/$DATE.launch.sh"
echo "started on the rig at $(date -u +%H:%M:%S)Z = $(TZ=Europe/Moscow date +%H:%M) MSK; the marks: $RW/$DATE.status"
fi
[ "$mode" = --no-wait ] && exit 0

# -------------------------------------------------------------------- to the end
n=1; t0=$(date +%s); last="${DONE_ALREADY:-}"
while :; do
  out=$(rig "tail -n +$n $RW/$DATE.status" || true)
  if [ -n "$out" ]; then
    n=$((n + $(printf '%s\n' "$out" | wc -l)))
    printf '%s\n' "$out" | cut -c1-420
    last=$(printf '%s\n' "$out" | tail -n 1)
  fi
  case "$last" in *"WATCH DONE"*|*"WATCH STOPPED"*|*"WATCH END"*) break ;; esac
  if [ $(( $(date +%s) - t0 )) -gt $(( 3 * 3600 )) ]; then echo "gave up waiting after 3 h (the run goes on: $RW/$DATE.status)"; exit 5; fi
  sleep 60
done
res=0
mkdir -p "$WD/runs/$STAMP"
if bash "$CT" pull "$RW/$DATE-results.tgz" "$WD/runs/$STAMP/results.tgz" > /dev/null 2>&1; then
  tar xzf "$WD/runs/$STAMP/results.tgz" -C "$WD/runs/$STAMP" 2>/dev/null || true
  echo "results: $WD/runs/$STAMP/"
fi
case "$last" in
  *"WATCH DONE: PREP AVAILABLE"*) python3 -I "$R/scripts/upstream-check.py" --mark-tested ok ;;
  *"WATCH DONE: FAILED"*) python3 -I "$R/scripts/upstream-check.py" --mark-tested failed ;;
  *) python3 -I "$R/scripts/upstream-check.py" --mark-tested aborted; res=5 ;;
esac
echo "production on the rig now: $(rig 'echo "$(docker inspect -f "{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}" qwen-intel 2>/dev/null), health $(curl -s -m 10 -o /dev/null -w "%{http_code}" http://127.0.0.1:8080/health)"' | tail -n 1)"
exit $res
