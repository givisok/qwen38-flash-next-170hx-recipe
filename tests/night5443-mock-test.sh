#!/bin/bash
# night5443-mock-test.sh - the night's chain of the trial of 2026-12-17
# (runs/trial-5443-20261216/night5443.sh) on fixtures with a fake clock (date
# +%s reads a file, sleep adds to it and waits 0.05 s): the check mode on a
# rig where everything is in place and on four where it is not; the night
# that goes to its end; a server never quiet; a reference that fails; the
# baseline arm that fails; production that stops serving after the references
# and after the arm; a guard and a trial launcher that refuse; a follow that
# never ends; a start in the future; the busy hold for the host's quiet
# check (started with the chain, released on every end, a stale one refused,
# one that does not run). Every stand-in writes its call, so the order of the
# chain is read. Nothing here touches a server, docker or the
# rig. On any machine, about half a minute.
#   usage: tests/night5443-mock-test.sh [the script]
set -u
S=${1:-$(dirname "$0")/../runs/trial-5443-20261216/night5443.sh}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/night5443-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
n() { cat "$1" 2>/dev/null | wc -l | tr -d ' '; }
before() {  # $2 comes before $3 in the calls of $1
  local a b; a=$(grep -nF -- "$2" "$1/calls" | head -n 1 | cut -d: -f1); b=$(grep -nF -- "$3" "$1/calls" | head -n 1 | cut -d: -f1)
  [ -n "$a" ] && [ -n "$b" ] && [ "$a" -lt "$b" ]
}
mk() {  # $1 = name: a rig where everything is in place
  local c=$T/$1 w
  mkdir -p "$c/run/jump-next" "$c/kit/bin" "$c/kit/bin2" "$c/kit/night" "$c/here" "$c/stubs"
  echo vllm-jump-test:f8d35134 > "$c/img"; echo 200 > "$c/health"; echo 0 > "$c/load"
  # the stand-in of the busy hold: it is on unless the case says it did not start
  printf '#!/bin/bash\necho "hold called" >> "%s/calls"\n[ -e "%s/nohold" ] || touch "%s/hold.on"\n' "$c" "$c" "$c" > "$c/here/bench_hold5443.sh"
  for f in pre44.sh guard44.sh trial44.sh kept44.sh probes44.sh postwait44.sh post44.sh deadline44.sh bin/base-trial.sh; do echo x > "$c/kit/$f"; done
  echo "2026-12-15T02:56:43Z the switch ended rc=0" > "$c/kit/guard.log"   # the fixed guard's log of an earlier trial, ended by its own restore
  echo 'echo ok' > "$c/tree.sh"; echo 'echo yes' > "$c/there.sh"; echo 'echo ok' > "$c/config.sh"; echo 'echo ok' > "$c/guardsha.sh"
  # the stand-ins of the chain: each writes its call; the guard and the trial may refuse
  cat > "$c/here/guard5443.sh" <<EOF
#!/bin/bash
echo "guard called" >> "$c/calls"
[ -e "$c/guard.no" ] && { echo "NOT STARTED: the stand-in refuses"; exit 1; }
touch "$c/guard.on"; echo "the fixed guard is on (grace 1800 s): guard on"
EOF
  cat > "$c/here/trial5443-go.sh" <<EOF
#!/bin/bash
echo "trial called HEAD=\$HEAD" >> "$c/calls"
[ -e "$c/trial.no" ] && { echo "NOT STARTED: the stand-in refuses"; exit 1; }
echo "started, pid 123"
[ -e "$c/longnight" ] && echo 1 > "$c/watchers"
echo "\$(date -u +%FT%TZ) trial over (the stand-in)" > "$c/trial.status"
EOF
  for w in kept5443.sh probes5443.sh dc5443.sh postwait44.sh deadline5443.sh; do
    printf '#!/bin/bash\necho "%s called" >> "%s/calls"\n' "$w" "$c" > "$c/here/$w"
  done
  # the before pass and the baseline arm
  cat > "$c/pre.sh" <<EOF
#!/bin/bash
echo "pre called" >> "$c/calls"
[ -e "$c/pre.no" ] && { echo "PRE FAILED: the baseline arm none is not done (rc=1, tag none)"; exit 1; }
[ -e "$c/preflip" ] && echo down > "$c/health"
echo nextbase-mock > "$c/kit/baseline.tag"
echo "\$(date -u +%FT%TZ) PRE DONE: baseline nextbase-mock; health 200"
EOF
  # the decode-consistency reference on production
  cat > "$c/dc.sh" <<EOF
#!/bin/bash
echo "ref DC_SALT=\$DC_SALT rows=\${DC_SALT_ROWS:-none} tag=\$1 max=\$2" >> "$c/calls"
[ -e "$c/refa-fails" ] && [ "\$DC_SALT" = 15110201 ] && exit 1
[ -e "$c/dcflip" ] && echo down > "$c/health"
mkdir -p "$c/run/jump-next"; echo '{}' > "$c/run/jump-next/dc-\$1.json"
EOF
  # the fake clock
  date +%s > "$c/now"
  cat > "$c/stubs/date" <<EOF
#!/bin/bash
if [ "\$1" = "+%s" ]; then cat "$c/now"; exit 0; fi
if [ "\$1" = "-u" ] && [ "\$2" = "+%FT%TZ" ]; then /usr/bin/date -u -d "@\$(cat "$c/now")" +%FT%TZ; exit 0; fi
exec /usr/bin/date "\$@"
EOF
  printf '#!/bin/bash\necho "$1" >> "%s/sleeps"\necho $(( $(cat "%s/now") + $1 )) > "%s/now"\n/usr/bin/sleep 0.05\n' "$c" "$c" "$c" > "$c/stubs/sleep"
  chmod +x "$c/stubs/"* "$c/here/"* "$c"/*.sh
  echo "$c"
}
go() {  # $1 = the case's directory, $2 = the mode, $3.. = assignments; prints rc
  local c=$1 mode=$2; shift 2; local rc
  env RUN=$c/run K=$c/kit J=$c/run/jump-next HERE=$c/here N=$c/kit/night \
    START=${START:-0} QUIET_WAIT=${QUIET_WAIT:-10} QUIET_GAP=${QUIET_GAP:-2} FOLLOW_WAIT=${FOLLOW_WAIT:-20} POLL=1 GAP=0 \
    PRE=$c/pre.sh DC=$c/dc.sh STATUS=$c/trial.status ON=$c/guard.on POSTWAIT=$c/here/postwait44.sh \
    HEALTHY_CMD="[ \"\$(cat $c/health)\" = 200 ]" IMG_CMD="cat $c/img" \
    OTHERS_CMD="cat $c/others 2>/dev/null" DRIVERS_CMD="cat $c/drivers 2>/dev/null || echo 0" WATCHERS_CMD="cat $c/watchers 2>/dev/null || echo 0" \
    TREE_CMD="bash $c/tree.sh" IMAGE_CMD="bash $c/there.sh" CONFIG_CMD="bash $c/config.sh" GUARD_SHA_CMD="bash $c/guardsha.sh" LOAD_CMD="cat $c/load" \
    HOLD_CMD="[ -e $c/hold.on ]" GUARD_CMD="[ -e $c/guardproc ]" GL=$c/kit/guard.log \
    PATH="$c/stubs:$PATH" "$@" bash "$S" "$mode" > "$c/run.out" 2>&1 < /dev/null
  echo $?
}
log() { echo "$1/kit/night/night5443.log"; }

echo "== 1 check on a rig where everything is in place: said so, nothing started"
c=$(mk good)
rc=$(go $c check START=$(TZ=Europe/Moscow date -d '2026-12-16 23:30:00' +%s))
check "rc 0" test "$rc" = 0
check "said so" grepq "CHECK OK: everything is in place; nothing was started" $(log $c)
check "the candidate named" grepq "the candidate: 5443de9e97 \+ the hand port 29319c7f57 \(/root/src/vllm-jump/watch-20261215-fork\)" $(log $c)
check "the plan names the start, the salts, the arm and the hold" grepq "the plan: the start 2026-12-16 23:30:00 MSK; the quiet gate \(two readings 2 s apart, at most 10 s\); the decode-consistency references on production \(salts 15110201 15110301\); .*pre\.sh \(the before pass, the baseline arm\); then the hold .*bench_hold5443\.sh, .*guard5443\.sh, .*trial5443-go\.sh, and detached .*kept5443\.sh, .*probes5443\.sh, .*dc5443\.sh, .*postwait44\.sh, .*deadline5443\.sh; the follow at most 20 s$" $(log $c)
check "nothing was called" test ! -e $c/calls
c=$(mk defaults); grep -qF "date -d '2026-12-16 23:30:00' +%s" "$S" && grep -qF 'QUIET_WAIT=${QUIET_WAIT:-4800}' "$S"; check "the rig's own numbers are in the script: the start 23:30 MSK of 2026-12-16, the gate 4800 s" test $? = 0
c=$(mk stalehold); touch $c/hold.on
rc=$(go $c check)
check "rc 1" test "$rc" = 1
check "a stale hold is refused" grepq "NIGHT STOPPED: a hold of an earlier chain still runs \(bench_hold5443\.sh\): end it first \(touch its release file\), then start" $(log $c)
check "nothing was called" test ! -e $c/calls

echo "== 2 check: the tree is not as prepared"
c=$(mk badtree); echo 'echo "the candidate tree is at 1111111111, not at 29319c7f57"' > $c/tree.sh
rc=$(go $c check)
check "rc 1" test "$rc" = 1
check "the reason is the tree's" grepq "NIGHT STOPPED: the candidate tree is at 1111111111, not at 29319c7f57" $(log $c)
check "nothing was called" test ! -e $c/calls

echo "== 3 check: the guard's ON file of an earlier trial - set aside; a guard that is on - refused"
c=$(mk onfile); touch $c/guard.on
rc=$(go $c check)
check "an ended one: rc 0" test "$rc" = 0
check "an ended one: said so" grepq "the guard's ON file of an earlier trial is set aside: no guard runs, its log ends with its own last word" $(log $c)
check "an ended one: set aside under the night's directory, gone from the kit's" test ! -e $c/guard.on -a "$(ls $c/kit/night/guard.on.*.prev 2>/dev/null | wc -l)" = 1
c=$(mk onguard); touch $c/guard.on $c/guardproc
rc=$(go $c check)
check "a guard that runs: rc 1" test "$rc" = 1
check "a guard that runs: said so" grepq "NIGHT STOPPED: the fixed guard runs and its ON file is there .*: a trial's guard is on" $(log $c)
check "the file is left where it was" test -e $c/guard.on
for case in "mid~2026-12-16T20:00:00Z guard on: grace 1800 s~the guard's ON file is there .* and its log does not end with the guard's own last word \(the last line: 2026-12-16T20:00:00Z guard on: grace 1800 s\): a trial's guard is on or was not closed" "nothing~~the guard's ON file is there .* and its log does not end with the guard's own last word \(the last line: \): a trial's guard is on or was not closed" "ending~2026-12-16T20:00:00Z the window of 1800 s is over: restoring through switch-to.sh~the guard's ON file is there .* \(the last line: 2026-12-16T20:00:00Z the window of 1800 s is over: restoring through switch-to\.s\): a trial's guard is on or was not closed"; do
  name=${case%%~*}; rest=${case#*~}; line=${rest%%~*}; why=${rest#*~}
  c=$(mk on-$name); touch $c/guard.on; echo "$line" > "$c/kit/guard.log"
  rc=$(go $c check)
  check "$name: rc 1" test "$rc" = 1
  check "$name: the reason" grepq "NIGHT STOPPED: $why" $(log $c)
  check "$name: the file is left" test -e $c/guard.on
done

echo "== 4 check: another container, a driver, a watcher, the candidate's image missing, the config wrong, the guard's bytes wrong"
for case in "others:echo side > \$c/others:another container runs: side" "drivers:echo 1 > \$c/drivers:1 driver\(s\) or watcher\(s\) of a trial or a window run" "watchers:echo 1 > \$c/watchers:1 guard or watcher\(s\) of a trial run" "image:echo no > \$c/there.sh:the candidate's image vllm-jump-test:5443de9e is not on the rig" "config:echo 'echo the config is not the gated one' > \$c/config.sh:the config is not the gated one" "guardsha:echo 'echo the guard is not the fixed one' > \$c/guardsha.sh:the guard is not the fixed one"; do
  name=${case%%:*}; rest=${case#*:}; cmd=${rest%%:*}; why=${rest#*:}
  c=$(mk no-$name); eval "$cmd"
  rc=$(go $c check)
  check "$name: rc 1" test "$rc" = 1
  check "$name: the reason" grepq "NIGHT STOPPED: $why" $(log $c)
  check "$name: nothing was called" test ! -e $c/calls
done

echo "== 5 check: nothing serves, or not production's image"
c=$(mk down); echo down > $c/health
rc=$(go $c check); check "nothing serves: rc 1" test "$rc" = 1; check "said so" grepq "NIGHT STOPPED: nothing serves \(health is not 200\)" $(log $c)
c=$(mk cand); echo vllm-jump-test:5443de9e > $c/img
rc=$(go $c check); check "another image: rc 1" test "$rc" = 1; check "said so" grepq "NIGHT STOPPED: not production's image that serves: vllm-jump-test:5443de9e" $(log $c)

echo "== 6 the night goes to its end: the references, the arm, the guard, the trial, the five watchers; NIGHT DONE"
c=$(mk night)
rc=$(go $c go)
check "rc 0" test "$rc" = 0
check "NIGHT DONE" grepq "NIGHT DONE: production serves \(health 200, the image vllm-jump-test:f8d35134\) [0-9]+ min after the chain; the trial's last mark: .*trial over \(the stand-in\)" $(log $c)
check "the two references with their salts, tags a and b, 150 tokens" grepq "^ref DC_SALT=15110201 rows=1 tag=prod5443-a max=150$" $c/calls
check "the second reference" grepq "^ref DC_SALT=15110301 rows=1 tag=prod5443-b max=150$" $c/calls
check "both salts are left for the candidate" test "$(tr '\n' ' ' < $c/kit/night/dc.salts)" = "15110201 15110301 "
check "the references before the arm" before $c "ref DC_SALT=15110301" "pre called"
check "the arm before the hold" before $c "pre called" "hold called"
check "the hold before the guard" before $c "hold called" "guard called"
check "the hold said on" grepq "the hold is on \(.*bench_hold5443\.sh\): busy for the host's quiet check until this script ends" $(log $c)
check "the hold is released at the end" test -e $c/kit/night/hold.release
check "the guard before the trial" before $c "guard called" "trial called"
check "the trial was started by the launcher's stand-in" grepq "^trial called HEAD=$" $c/calls
for w in kept5443.sh probes5443.sh dc5443.sh postwait44.sh deadline5443.sh; do
  check "$w started after the trial" before $c "trial called" "$w called"
done
check "the guard stays on" test -e $c/guard.on
check "the arm's done line was read" grepq "the baseline arm nextbase-mock is done" $(log $c)
check "the chain is on" grepq "the chain is on: started, pid 123; the watchers started" $(log $c)
check "no NOTE of a failed reference" notgrepq "NOTE: the decode-consistency reference" $(log $c)
check "the calibration reading on the production that is back: the first salt, after the watchers" grepq "^ref DC_SALT=15110201 rows=1 tag=prod5443-after-a max=150$" $c/calls
check "it is the last call of the chain" test "$(tail -n 1 $c/calls)" = "ref DC_SALT=15110201 rows=1 tag=prod5443-after-a max=150"
check "said so" grepq "the calibration reading on the production that is back \(salt 15110201\): rc=0 in [0-9]+ s" $(log $c)
l1=$(grep -nF "the calibration reading on the production that is back" $(log $c) | head -n 1 | cut -d: -f1); l2=$(grep -nF "NIGHT DONE" $(log $c) | head -n 1 | cut -d: -f1)
check "NIGHT DONE comes after it" test -n "$l1" -a -n "$l2" -a "$l1" -lt "$l2"

echo "== 7 the server is never quiet: nothing touched"
c=$(mk busy); echo 1 > $c/load
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "said so" grepq "NIGHT STOPPED: the server was not quiet for 2 s in 10 s \(the last load: 1\)" $(log $c)
check "no reference, no arm, no chain" test ! -e $c/calls
check "no hold started, nothing to release" test ! -e $c/kit/night/hold.release

echo "== 8 one reference fails: said, its salt is not left for the candidate, the chain goes on"
c=$(mk reffail); touch $c/refa-fails
rc=$(go $c go)
check "rc 0" test "$rc" = 0
check "said so" grepq "NOTE: the decode-consistency reference a \(salt 15110201\) failed on production \(rc=1 in [0-9]+ s\) - the short steps are not read with it" $(log $c)
check "the second is left alone" test "$(tr '\n' ' ' < $c/kit/night/dc.salts)" = "15110301 "
check "the calibration reading takes the salt that is left" grepq "^ref DC_SALT=15110301 rows=1 tag=prod5443-after-a max=150$" $c/calls
check "NIGHT DONE" grepq "NIGHT DONE" $(log $c)

echo "== 9 the baseline arm fails: the chain is not started"
c=$(mk armfail); touch $c/pre.no
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "said so" grepq "NIGHT STOPPED: the baseline arm is not done \(rc=1, tag none\) - the chain is not started" $(log $c)
check "no guard, no trial" notgrepq "guard called" $c/calls
check "no watcher's output file" test ! -e $c/kit/night/kept5443.sh.out

echo "== 10 production stops serving after the references, and after the arm"
c=$(mk dcflip); touch $c/dcflip
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "said so" grepq "NIGHT STOPPED: production does not serve after the references" $(log $c)
check "no arm" notgrepq "pre called" $c/calls
c=$(mk preflip); touch $c/preflip
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "said so" grepq "NIGHT STOPPED: production does not serve after the arm - the chain is not started" $(log $c)
check "no guard" notgrepq "guard called" $c/calls

echo "== 11 the guard refuses: the trial is not started"
c=$(mk guardno); touch $c/guard.no
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "said so" grepq "NIGHT STOPPED: the chain is not started" $(log $c)
check "the guard's word is kept" grepq "the guard did not start: NOT STARTED: the stand-in refuses" $(log $c)
check "the hold was started and is released" grepq "^hold called$" $c/calls
check "the release file is there" test -e $c/kit/night/hold.release
check "no trial, no watchers" notgrepq "trial called" $c/calls

echo "== 12 the trial's launcher refuses: the guard's ON file is removed, no watcher starts"
c=$(mk trialno); touch $c/trial.no
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "the ON file removed" test ! -e $c/guard.on
check "the hold released" test -e $c/kit/night/hold.release
check "said so" grepq "the guard's ON file is removed: the guard leaves by itself" $(log $c)
check "the launcher's word is kept" grepq "NIGHT STOPPED: the trial's launcher: NOT STARTED: the stand-in refuses" $(log $c)
for w in kept5443.sh probes5443.sh dc5443.sh postwait44.sh deadline5443.sh; do
  check "$w was not started" notgrepq "$w called" $c/calls
done

echo "== 13 the follow never ends: said after its wait, rc 1"
c=$(mk longnight); touch $c/longnight
rc=$(go $c go)
check "rc 1" test "$rc" = 1
check "said so" grepq "NIGHT: the follow's 20 s are over - health 200, the image vllm-jump-test:f8d35134, watchers 1, drivers 0" $(log $c)
check "the chain did start" grepq "the chain is on" $(log $c)
check "the hold released even on this end" test -e $c/kit/night/hold.release

echo "== 13a the hold does not run after its start: said, the chain goes on"
c=$(mk nohold); touch $c/nohold
rc=$(go $c go)
check "rc 0" test "$rc" = 0
check "said so" grepq "NOTE: the hold does not run after its start \(.*bench_hold5443\.sh\) - the host's quiet check does not know this chain" $(log $c)
check "NIGHT DONE" grepq "NIGHT DONE" $(log $c)

echo "== 14 a start in the future: the chain waits for it"
c=$(mk late); sleep 2
rc=$(go $c go START=$(( $(date +%s) + 90 )))
check "rc 0" test "$rc" = 0
check "NIGHT DONE" grepq "NIGHT DONE" $(log $c)
check "at most 90 polls were slept through, then the rest" test "$(n $c/sleeps)" -ge 20 -a "$(n $c/sleeps)" -le 200

echo "== 15 the usage line"
c=$(mk usage)
rc=$(go $c nonsense)
check "rc 2" test "$rc" = 2
check "said so" grepq "usage: night5443.sh \[check\|go\]" $c/run.out

echo "night5443-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
