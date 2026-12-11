#!/bin/bash
# trial49-probes-mock-test.sh - the probes of a kept candidate
# (trial49-probes.sh, offer 50) on fixtures: the watcher's last line (the
# draws taken, not taken, none), the time left in the guard's grace, the
# serving image, the health, a stand-in for prod-refs.sh. Every case is a
# fresh directory; nothing here touches a server, docker or the rig.
#   usage: tests/trial49-probes-mock-test.sh [the script]   (default:
#          TRIAL49_PROBES or ./)
set -u
S=${1:-${TRIAL49_PROBES:-$(dirname "$0")/../runs/offer49-20261211/trial49-probes.sh}}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t49p-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
mk() {  # $1 = name: the case's directory with the stand-in for prod-refs.sh and the watcher's log; prints the directory
  local c=$T/$1; mkdir -p "$c/run"
  cat > "$c/refs.sh" <<EOF
#!/bin/bash
echo "PROD_IMAGE=\$PROD_IMAGE BUDGET=\$BUDGET OUT=\$1 YML=\$(basename "\$2")" > "\$1/refs.env"
echo "\$(date -u +%FT%TZ) probe one rc=0 in 3 s -> prod-one.out" >> "\$1/prod-refs.log"
EOF
  : > "$c/kept.log"; echo "$c"
}
go() {  # $1 = the case's directory, $2 = the watcher's last line or empty, $3 = the seconds left in the grace, $4.. = more assignments; prints the script's rc
  local c=$1 line=$2 left=$3; shift 3; local rc
  [ -z "$line" ] || echo "2026-12-11T03:00:00Z $line" > "$c/kept.log"
  env RUN=$c/run D=$c W=$c KEPTLOG=$c/kept.log GUARDLOG=$c/guard.log OUT=$c/probes REFS=$c/refs.sh \
    POLL=1 WAIT=3 KEPT_AT_CMD="echo \$(( \$(date +%s) + $left - 900 ))" IMG_CMD='echo vllm-jump-test:a7969e71' HEALTHY_CMD=true "$@" \
    bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 the draws are taken and the grace has time: the four probes run with the candidate's image, a budget and the candidate's config"
c=$(mk drew); go $c "the draws rc=0 :: prompt_tokens=139242 ttft=16.2 s" 600 WATCHER_CMD=true > /dev/null
check "the stand-in ran" test -e $c/probes/refs.env
check "PROD_IMAGE is the candidate, the budget is the time left less a minute, the output directory is the probes'" grepq "PROD_IMAGE=vllm-jump-test:a7969e71 BUDGET=540 OUT=$c/probes " $c/probes/refs.env
check "the config handed over is the candidate's" grepq "YML=jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml" $c/probes/refs.env
check "rc 0 and the probes' lines are repeated" grepq "the probes rc=0 :: probe one rc=0 in 3 s" $c/trial49-probes.log

echo "== 2 the watcher is gone and took no draws: no probes"
c=$(mk gone); go $c "" 600 WATCHER_CMD=false > /dev/null
check "said so" grepq "the watcher is gone and took no draws: no probes" $c/trial49-probes.log
check "no probes" test ! -e $c/probes/refs.env

echo "== 3 the draws failed inside the watcher: the line still says the draws ran - the probes go"
c=$(mk failed); go $c "the draws rc=1 ::" 600 WATCHER_CMD=false > /dev/null
check "the stand-in ran" test -e $c/probes/refs.env

echo "== 4 the watcher found another image: no probes"
c=$(mk other); go $c "not the candidate that serves (vllm-jump-test:f8d35134): no draws" 600 WATCHER_CMD=false > /dev/null
check "said so" grepq "the watcher took no draws \(not the candidate that serves" $c/trial49-probes.log
check "no probes" test ! -e $c/probes/refs.env

echo "== 5 too little of the grace left: no probes"
c=$(mk late); go $c "the draws rc=0 ::" 200 WATCHER_CMD=false > /dev/null
check "said so" grepq "only [0-9]+ s of the guard's grace left: no probes" $c/trial49-probes.log
check "no probes" test ! -e $c/probes/refs.env

echo "== 6 kept, but another image serves: no probes"
c=$(mk img); go $c "the draws rc=0 ::" 600 WATCHER_CMD=false IMG_CMD='echo vllm-jump-test:f8d35134' > /dev/null
check "said so" grepq "not the candidate that serves \(vllm-jump-test:f8d35134\): no probes" $c/trial49-probes.log
check "no probes" test ! -e $c/probes/refs.env

echo "== 7 the trial restored production without keeping the candidate: no probes"
c=$(mk restored); go $c "the trial ended without keeping the candidate: RESTORED 200" 600 WATCHER_CMD=false > /dev/null
check "said so" grepq "the watcher took no draws \(the trial ended without keeping" $c/trial49-probes.log
check "no probes" test ! -e $c/probes/refs.env

echo "== 8 the script parses"
check "bash -n" bash -n "$S"

rm -rf "$T"
echo "trial49-probes-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
