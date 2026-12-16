#!/bin/bash
# dc5443-mock-test.sh - the short-step watcher of the trial of 2026-12-17
# (runs/trial-5443-20261216/dc5443.sh) on fixtures: no word from probes44.sh,
# a word that says no candidate was kept, the wrong image, nothing serving,
# no salt with a reference, two readings taken, a run without its data file,
# one that fails, one too quick for a reading, a bad token among the salts,
# and an old line of the watcher not acted upon; the probe's knob for a
# salted prompt (DC_SALT_ROWS=1) is handed to every reading. The watcher's lines are
# written as probes44.sh writes them, UTC stamp first. Nothing here touches a
# server, docker or the rig. On any machine, a few seconds.
#   usage: tests/dc5443-mock-test.sh [the script]
set -u
S=${1:-$(dirname "$0")/../runs/trial-5443-20261216/dc5443.sh}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/dc5443-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
n() { cat "$1" 2>/dev/null | wc -l | tr -d ' '; }
mk() {  # $1 = name, $2 = the serving image, $3 = health, $4 = the watcher's line already in its log, $5 = the salts
  local c=$T/$1 i=${2:-vllm-jump-test:5443de9e} h=${3:-200}
  mkdir -p "$c/run/jump-next" "$c/night" "$c/stubs"
  echo "$i" > "$c/img"; echo "$h" > "$c/health"
  [ -n "${4:-}" ] && echo "2026-12-16T20:00:00Z $4" > "$c/probes44.log"
  [ -n "${5:-}" ] && printf '%s\n' $5 > "$c/night/dc.salts"
  # the stand-in of decode-consistency.sh: the call with its salt and tag, the data file, the rc
  cat > "$c/dc.sh" <<EOF
#!/bin/bash
echo "DC_SALT=\$DC_SALT rows=\${DC_SALT_ROWS:-none} tag=\$1 max=\$2" >> "$c/calls"
[ -e "$c/failb" ] && [ "\$DC_SALT" = 15110301 ] && exit 1
[ -e "$c/nodata" ] || echo '{}' > "$c/run/jump-next/dc-\$1.json"
exit 0
EOF
  # a stand-in sleep that stays quick: the first call may bring the watcher's line (then the log is newer than the start)
  cat > "$c/stubs/sleep" <<EOF
#!/bin/bash
[ -n "\${LATE:-}" ] && [ ! -e "$c/written" ] && { echo "\$(date -u +%FT%TZ) \$LATE" > "$c/probes44.log"; touch "$c/written"; }
exit 0
EOF
  chmod +x "$c/dc.sh" "$c/stubs/sleep"
  echo "$c"
}
go() {  # $1 = the case's directory, $2.. = assignments; prints the watcher's rc
  local c=$1; shift; local rc
  env RUN=$c/run D=$c O=$c/night WATCH=$c/probes44.log REF=$c/dc.start OUTDIR=$c/run/jump-next \
    DC=$c/dc.sh TAG=trial5443 SALTS_FILE=$c/night/dc.salts POLL=1 WAIT=2 MIN_RUN_S=0 \
    IMG_CMD="cat $c/img" HEALTHY_CMD="[ \"\$(cat $c/health)\" = 200 ]" PATH="$c/stubs:$PATH" "$@" bash "$S" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 no word from probes44.sh: nothing is read, nothing touched"
c=$(mk noword)
rc=$(go $c)
check "rc 0" test "$rc" = 0
check "said so" grepq "no word from probes44.sh after 2 s: no readings, nothing touched" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "== 2 the watcher says no candidate was kept: the watcher leaves"
c=$(mk nokept vllm-jump-test:5443de9e 200 "" "15110201 15110301")
rc=$(go $c LATE="no kept candidate to probe: this one leaves")
check "rc 0" test "$rc" = 0
check "said so" grepq "no kept candidate to read: this one leaves" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "== 3 the watcher says it is not the candidate that serves: the same"
c=$(mk wrongimg vllm-jump-test:5443de9e 200 "" "15110201")
rc=$(go $c LATE="not the candidate that serves (vllm-jump-test:f8d35134): no probes")
check "rc 0" test "$rc" = 0
check "said so" grepq "no kept candidate to read: this one leaves" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "== 4 the probes are done but not the candidate's image serves: no readings"
c=$(mk other vllm-jump-test:f8d35134 200 "" "15110201")
rc=$(go $c LATE="probes done: health 200")
check "rc 0" test "$rc" = 0
check "said so" grepq "not the candidate that serves \(vllm-jump-test:f8d35134\): no readings" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "== 5 the probes are done but nothing serves: no readings"
c=$(mk down vllm-jump-test:5443de9e down "" "15110201")
rc=$(go $c LATE="probes done: health down")
check "rc 0" test "$rc" = 0
check "said so" grepq "nothing serves: no readings" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "== 6 no salt with a reference on production: the short steps are not read"
c=$(mk nosalt)
rc=$(go $c LATE="probes done: health 200")
check "rc 0" test "$rc" = 0
check "said so" grepq "no salt with a reference on production .*: the short steps are not read" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "== 7 two salts with a reference: two readings, a and b, 150 tokens each"
c=$(mk two vllm-jump-test:5443de9e 200 "" "15110201 15110301")
rc=$(go $c LATE="probes done: health 200")
check "rc 0" test "$rc" = 0
check "the first reading: salt a" grepq "^DC_SALT=15110201 rows=1 tag=trial5443-a max=150$" $c/calls
check "the second reading: salt b" grepq "^DC_SALT=15110301 rows=1 tag=trial5443-b max=150$" $c/calls
check "two calls, no more" test "$(n $c/calls)" = 2
check "said done" grepq "dc done: 2 reading\(s\), 0 failed; health 200" $c/dc5443.log
check "both data files are there" test -e $c/run/jump-next/dc-trial5443-a.json -a -e $c/run/jump-next/dc-trial5443-b.json

echo "== 8 a run without its data file is no reading"
c=$(mk nodata vllm-jump-test:5443de9e 200 "" "15110201 15110301"); touch $c/nodata
rc=$(go $c LATE="probes done: health 200")
check "rc 1" test "$rc" = 1
check "said what is missing" grepq "dc a \(salt 15110201\) rc=0 in [0-9]+ s, the data file no" $c/dc5443.log
check "counted" grepq "dc done: 2 reading\(s\), 2 failed" $c/dc5443.log

echo "== 9 one run fails: the other still counts"
c=$(mk onefail vllm-jump-test:5443de9e 200 "" "15110201 15110301"); touch $c/failb
rc=$(go $c LATE="probes done: health 200")
check "rc 1" test "$rc" = 1
check "said rc=1 for b" grepq "dc b \(salt 15110301\) rc=1 in [0-9]+ s" $c/dc5443.log
check "counted" grepq "dc done: 2 reading\(s\), 1 failed" $c/dc5443.log

echo "== 10 a run of a few seconds is no reading (MIN_RUN_S as on the rig)"
c=$(mk quick vllm-jump-test:5443de9e 200 "" "15110201")
rc=$(go $c LATE="probes done: health 200" MIN_RUN_S=5)
check "rc 1" test "$rc" = 1
check "counted as failed" grepq "dc done: 1 reading\(s\), 1 failed" $c/dc5443.log

echo "== 11 a token that is not a salt: said, counted"
c=$(mk badtoken vllm-jump-test:5443de9e 200 "" "abc 15110301")
rc=$(go $c LATE="probes done: health 200")
check "rc 1" test "$rc" = 1
check "said so" grepq "FAILED: 'abc' is not a salt" $c/dc5443.log
check "the salt is read, the token is not" grepq "^DC_SALT=15110301 rows=1 tag=trial5443-a max=150$" $c/calls
check "counted" grepq "dc done: 1 reading\(s\), 1 failed" $c/dc5443.log

echo "== 12 the watcher's line of an earlier run (the log older than this start) is not acted upon"
c=$(mk oldline vllm-jump-test:5443de9e 200 "probes done: health 200" "15110201")
rc=$(go $c)
check "rc 0" test "$rc" = 0
check "no word" grepq "no word from probes44.sh after 2 s: no readings, nothing touched" $c/dc5443.log
check "the probe was not called" test "$(n $c/calls)" = 0

echo "dc5443-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
