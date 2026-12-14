#!/bin/bash
# trial44-post-mock-test.sh - the post pass of the trial of 2026-12-14
# (post44.sh: the references, the logprobs of the boot, the lanes, a storm,
# bi_probe - on the production that is back) on a stand-in rig: every step's
# rc is in the pass's exit status, a step that did not run is said so, and
# bi_probe gets the key from ENV_FILE the way probes44.sh reads it. The
# first version of the script ran bi_probe without the key (rc=2 at once, NO
# READING) under rc=0; the test is red on it. docker and curl are stand-ins
# first on the PATH; the steps are small stand-ins writing their names into a
# calls file. Nothing here reaches a server, docker or the rig.
#   usage: tests/trial44-post-mock-test.sh [the script]
set -u
S=${1:-$(dirname "$0")/../runs/trial-44d1-20261214/post44.sh}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/t44post-mock.XXXXXX)
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
# the stand-ins of docker and curl
mkdir -p "$T/bin"
cat > "$T/bin/docker" <<'EOF'
#!/bin/bash
# stand-in docker: inspect answers by its format (the image, the start, or
# nothing for the mounts); ps prints the containers
for a in "$@"; do case "$a" in
  '{{.Config.Image}}') cat "$STUB_IMG"; exit 0;;
  started*) echo "started 2026-12-14T17:29:07Z restarts 0"; exit 0;;
  '{{range .Mounts}}'*) exit 0;;
esac; done
[ "$1" = ps ] && { cat "$STUB_PS"; exit 0; }
exit 0
EOF
cat > "$T/bin/curl" <<'EOF'
#!/bin/bash
# stand-in curl: /health answers what HEALTH says
echo "${HEALTH:-200}"
EOF
chmod +x "$T/bin/docker" "$T/bin/curl"
step() {  # $1 = the stand-in's file, $2 = its name in the calls file, $3 = the calls file: a step whose rc is RC_<name>
  mkdir -p "$(dirname "$1")"
  cat > "$1" <<EOF
#!/bin/bash
echo "$2" >> "$3"
exit "\${RC_$2:-0}"
EOF
  chmod +x "$1"
}
mk() {  # $1 = the case's directory: a stand-in rig with every step's stand-in; prints it
  local c=$T/$1 RUN=$T/$1/root D=$T/$1/root/runs/nd/trial-44d1-20261214 CALLS=$T/$1/root/runs/nd/trial-44d1-20261214/calls
  mkdir -p "$RUN/tools" "$RUN/runs/nd/pub" "$D/bin2" "$D/w46/before/lane"
  echo 'print("PLE files=1 table resident 1.00/1.00 GiB (100.0%) least=x 100%")' > "$RUN/tools/ple_lock.py"
  step "$D/bin2/prod-refs.sh" refs "$CALLS"
  step "$D/after.sh" after "$CALLS"
  step "$D/w46/w46-lane.sh" lane "$CALLS"
  step "$D/w46/w46-draws.sh" draw "$CALLS"
  cat > "$D/w46/w46-lane-table.py" <<'EOF'
print("== ms a step against before")
print("code          1       +0.0 ( +0.0 %)")
EOF
  # the stand-in of bi_probe.py: records whether the key is in its environment, never its value
  cat > "$RUN/runs/nd/pub/bi_probe.py" <<'EOF'
import os, sys
out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
seen = "present" if os.environ.get("QWEN38FN_API_KEY") else "absent"
with open(os.path.join(os.path.dirname(here), "bi.calls"), "a") as f:
    f.write("bi key " + seen + "\n")
print("BI-PROBE stand-in: INVARIANT")
sys.exit(int(os.environ.get("BI_RC", "0")))
EOF
  echo vllm-jump-test:f8d35134 > "$c/img"
  echo qwen-intel > "$c/ps"
  echo "$c"
}
go() {  # $1 = the case's directory, $2.. = more assignments (KEY=VALUE); prints the script's rc
  local c=$1; shift; local rc
  env PATH="$T/bin:$PATH" STUB_IMG="$c/img" STUB_PS="$c/ps" RUN="$c/root" PROD_IMAGE=vllm-jump-test:f8d35134 \
    ENV_FILE="$c/env" "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  rc=$?; echo $rc
}
D1() { echo "$1/root/runs/nd/trial-44d1-20261214"; }
calls() { cat "$(D1 $1)/calls" 2>/dev/null | tr '\n' ' '; }
L() { echo "$(D1 $1)/w46/post44.log"; }
BIC() { echo "$1/root/runs/nd/bi.calls"; }

echo "== 1 every step runs, bi_probe has the key: rc 0, nothing failed"
c=$(mk green); echo 'export QWEN38FN_API_KEY=DUMMYKEY7' > "$c/env"
rc=$(go $c)
check "rc 0" test "$rc" = 0
check "the four steps in order" test "$(calls $c)" = "refs after lane draw "
check "bi_probe ran with the key" grepq '^bi key present$' "$(BIC $c)"
check "bi_probe rc=0 on the line" grepq 'bi_probe rc=0 :: BI-PROBE stand-in: INVARIANT' "$(L $c)"
check "the done line counts no failure" grepq 'post done: health 200; steps failed or not run: 0; == ms a step against before' "$(L $c)"
check "the key's value is in neither the log nor bi_probe's output" test -z "$(grep -l 'DUMMYKEY7' "$(L $c)" "$(D1 $c)/bi-after.out" 2>/dev/null)"
check "the pass said what serves" grepq 'post: image vllm-jump-test:f8d35134, started 2026-12-14T17:29:07Z restarts 0; the yml mounted:  sha16 ; PLE: table resident 1.00/1.00 GiB \(100.0%\)' "$(L $c)"

echo "== 2 no env file: bi_probe is not run, said so, rc 1 (the first version's defect)"
c=$(mk noenv); rc=$(go $c)
check "rc 1" test "$rc" = 1
check "the four other steps ran" test "$(calls $c)" = "refs after lane draw "
check "bi_probe did not run" test ! -e "$(BIC $c)"
check "said so" grepq 'bi_probe NOT RUN: the key is not in the environment after '$c'/env' "$(L $c)"
check "the done line counts it" grepq 'steps failed or not run: 1;' "$(L $c)"

echo "== 3 an env file without the key: the same"
c=$(mk empty); echo 'export SOMETHING_ELSE=1' > "$c/env"; rc=$(go $c)
check "rc 1" test "$rc" = 1
check "bi_probe did not run" test ! -e "$(BIC $c)"
check "said so" grepq 'bi_probe NOT RUN: the key is not in the environment' "$(L $c)"

echo "== 4 bi_probe exits 2: its rc is on the line, the pass's rc is 1, the other steps ran"
c=$(mk birc); echo 'export QWEN38FN_API_KEY=DUMMYKEY7' > "$c/env"
rc=$(go $c BI_RC=2)
check "rc 1" test "$rc" = 1
check "the steps ran" test "$(calls $c)" = "refs after lane draw "
check "bi_probe rc=2 on the line" grepq 'bi_probe rc=2 :: BI-PROBE stand-in: INVARIANT' "$(L $c)"
check "the done line counts it" grepq 'steps failed or not run: 1;' "$(L $c)"

echo "== 5 a step fails (prod-refs rc 1): the pass goes on and its rc is 1"
c=$(mk refs); echo 'export QWEN38FN_API_KEY=DUMMYKEY7' > "$c/env"
rc=$(go $c RC_refs=1)
check "rc 1" test "$rc" = 1
check "every step ran" test "$(calls $c)" = "refs after lane draw "
check "the failed step's rc on the line" grepq 'prod-refs rc=1' "$(L $c)"
check "the done line counts one" grepq 'steps failed or not run: 1;' "$(L $c)"

echo "== 6 two steps fail (after.sh, the draw): counted as two"
c=$(mk two); echo 'export QWEN38FN_API_KEY=DUMMYKEY7' > "$c/env"
rc=$(go $c RC_after=1 RC_draw=1)
check "rc 1" test "$rc" = 1
check "counted as two" grepq 'steps failed or not run: 2;' "$(L $c)"

echo "== 7 nothing serves: ABORT, no step runs"
c=$(mk down); rc=$(go $c HEALTH=000)
check "rc 1" test "$rc" = 1
check "nothing ran" test -z "$(calls $c)"
check "said so" grepq 'ABORT: nothing serves: the post checks are not run' "$(L $c)"

echo "== 8 the candidate's image serves (production is not back): ABORT, no step runs"
c=$(mk cand); echo vllm-jump-test:44d15cc4 > "$c/img"; rc=$(go $c)
check "rc 1" test "$rc" = 1
check "nothing ran" test -z "$(calls $c)"
check "said so" grepq 'ABORT: the serving container is not on vllm-jump-test:f8d35134' "$(L $c)"

echo "== 9 another container runs: ABORT"
c=$(mk other); printf 'qwen-intel\nsneaky\n' > "$c/ps"; rc=$(go $c)
check "rc 1" test "$rc" = 1
check "nothing ran" test -z "$(calls $c)"
check "said so" grepq 'ABORT: another container runs' "$(L $c)"

echo "== 10 bi_probe.py is not where the pass looks: NOT RUN, said so, rc 1"
c=$(mk nobi); echo 'export QWEN38FN_API_KEY=DUMMYKEY7' > "$c/env"
rc=$(go $c BI=$c/root/nowhere.py)
check "rc 1" test "$rc" = 1
check "the four other steps ran" test "$(calls $c)" = "refs after lane draw "
check "said so" grepq 'bi_probe NOT RUN: bi_probe.py is not at '$c'/root/nowhere.py' "$(L $c)"

echo "== 11 every line of the pass's log carries the UTC stamp"
c=$(mk stamp); echo 'export QWEN38FN_API_KEY=DUMMYKEY7' > "$c/env"; go $c > /dev/null
check "every line stamped" test "$(grep -cvE '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z ' "$(L $c)")" = 0

rm -rf "$T"
echo "trial44-post-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
