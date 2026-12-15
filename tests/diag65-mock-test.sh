#!/bin/bash
# diag65-mock-test.sh <kit directory> - the diagnostic window of 2026-12-15
# (offer 69, the first half: the fix tree booted as it is, three probes) on a
# mock rig: tests/w62-mock-test.sh's scenarios on the same wrapper (its bytes
# unchanged) and this kit's one env file - the fix tree, its commit, the five
# probes in their order, production's salt base on the first reading - on
# stubs for curl, docker, iptables, pgrep and setsid, on any machine.
# usage: tests/diag65-mock-test.sh runs/diag-65-20261215
# Exit status 0 when every scenario passes.
K=$(readlink -f "${1:?the kit directory}")
R=$(dirname "$(dirname "$(readlink -f "$0")")")
T=$(mktemp -d /tmp/diag65-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
umask 022
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }
lacks() { if /usr/bin/grep -qE "$2" "$1" 2>/dev/null; then check 1 "$3"; else check 0 "$3"; fi; }
rcis() { [ "$(cat "$T/$1.rc")" = "$2" ]; check $? "$3 (rc $(cat "$T/$1.rc"))"; }
[ -f "$K/w62.sh" ] && [ -f "$K/w62-go.sh" ] && [ -f "$K/w62.env" ] || { echo "usage: $0 <kit directory> (no w62.sh there)"; exit 2; }
[ "$(sha256sum "$K/w62.sh" | cut -c1-16)" = "$(sha256sum "$R/runs/night-20261215/w62.sh" | cut -c1-16)" ]; check $? "S w62.sh is the wrapper that ran the night's two windows, its bytes unchanged"

# ---- the stubs
mkdir -p "$T/stubs"
printf '#!/bin/bash\necho "${CODE:-200}"\n' > "$T/stubs/curl"
cat > "$T/stubs/docker" <<'EOF'
#!/bin/bash
case "$1 $2 $3" in
  "ps -q"*) echo c1; [ -n "${OTHERS:-}" ] && echo c2 ;;
  "ps --format"*) echo qwen-intel; [ -n "${OTHERS:-}" ] && echo c2 ;;
  "inspect -f {{.Config.Image}}"*) echo "${SERVING:-vllm-jump-test:f8d35134}" ;;
  "inspect -f {{.State.StartedAt}}"*) echo "${STARTED:-2026-12-14T23:05:51Z}" ;;
  "image inspect"*) [ -n "${NOIMAGE:-}" ] && exit 1; exit 0 ;;
  *) exit 0 ;;
esac
EOF
printf '#!/bin/bash\n[ -z "${NOCHAIN:-}" ] && echo -N DOCKER\nexit 0\n' > "$T/stubs/iptables"
printf '#!/bin/bash\n[ -n "${BUSY:-}" ] && echo 424242\nexit 1\n' > "$T/stubs/pgrep"
printf '#!/bin/bash\necho "setsid-stub: starts nothing" >&2\nexit 1\n' > "$T/stubs/setsid"
chmod +x "$T/stubs/"*

# ---- the rig: the trial directory with the tested copies, the tree, the marks
D=$T/rig/runs/nd/trial-44d1-20261214
mkdir -p "$D/bin" "$D/bin2" "$D/w46" "$D/w62" "$T/rig/runs/jump-next/scripts" "$T/rig/runs/nd/dts" "$T/rig/tools/corpora" "$T/rig/configs"
cp "$R/scripts/second-boot.sh" "$R/scripts/trial-guard.sh" "$D/bin2/"
echo x > "$D/bin2/prod-refs.sh"
for f in jump-config-check.py jump-modelcheck.py deep-logprob.sh; do echo x > "$D/bin/$f"; done
cp "$R/scripts/base-trial.sh" "$D/bin/base-trial.sh"; chmod +x "$D/bin/base-trial.sh"
for f in "$T/rig/run-qwen38fn-jump.sh" "$T/rig/runs/nd/dts/run-qwen38fn-jump.a1-back.sh" "$T/rig/runs/jump-next/scripts/switch-to.sh" "$D/post44.sh"; do echo x > "$f"; chmod +x "$f"; done
echo x > "$T/rig/tools/corpora/corpus-code.txt"
YML=$T/rig/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml
echo x > "$YML"
echo nextbase-test > "$D/baseline.tag"
git init -q "$T/tree"; git -C "$T/tree" -c user.name=t -c user.email=t@t commit -q --allow-empty -m one
HEAD=$(git -C "$T/tree" rev-parse --short=10 HEAD)
YML_SHA=$(sha256sum "$YML" | cut -c1-16)
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" > "$D/w46/post44.log"; }
mark() { echo "$YML_SHA $HEAD" > "$D/w62/gates.done"; }
# a copy of the wrapper without the kit's env file beside it: the scenarios set their own knobs
mkdir -p "$T/kit"; cp "$K/w62.sh" "$T/kit/w62.sh"; W=$T/kit/w62.sh
run() {  # $1 = the scenario, $2 = the wrapper, rest = the environment
  local n=$1 w=$2; shift 2
  ( export PATH="$T/stubs:$PATH" RUN="$T/rig" D="$D" J="$T/rig/runs/jump-next" QWEN38FN_API_KEY=fixture-value-1 \
      FORK62="$T/tree" HEAD62="$HEAD" BASE62="$HEAD" IMAGE62=vllm-jump-test:44d15cc4 YML2="$YML" PROBES62=$'true\necho probe-two'
    env "$@" bash "$w" "${CMD-check}" > "$T/$n.out" 2>&1 < /dev/null ); echo $? > "$T/$n.rc"
}
rm -f "$D/w62/gates.done" "$D/w62/w62-ready" "$D/w46/post44.log"

# ---- C check: the preconditions
log "post done: health 200; steps failed or not run: 0; x"
run c1 "$W"
rcis c1 0 "C1 the whole kit: check ends with 0"
has "$T/c1.out" 'check: the preconditions hold' "C1 the preconditions hold"
has "$T/c1.out" "the gates: NOT passed on this file and tree \(mark: none\)" "C1 the gates: not passed without the mark"
has "$T/c1.out" 'the post pass on the boot that serves: done' "C1 the post pass: done on a fresh log"
has "$T/c1.out" 'the config: jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml, sha16 '"$YML_SHA" "C1 the config's sha16"
has "$T/c1.out" 'then the probes:' "C1 the plan"
has "$T/c1.out" '  true$' "C1 probe one is listed"
has "$T/c1.out" '  echo probe-two$' "C1 probe two is listed"
has "$T/c1.out" 'the DRY plan of second-boot.sh:' "C1 the DRY plan is asked"
# second-boot.sh reads its RUN as /root/qwen38fn and the key's env file: on the rig it prints the plan; here (no /root/qwen38fn) its refusal - either way it answered
has "$T/c1.out" 'dry run: stop; .* 2 probes; restore\. Nothing touched\.|abort: missing /root/qwen38fn/run-qwen38fn-jump\.sh' "C1 second-boot.sh answered the DRY plan (the plan on the rig, its refusal where /root/qwen38fn is not)"
lacks "$T/c1.out" 'ABORT' "C1 no refusal"
run c1b "$W" STARTED=2030-01-01T00:00:00Z
rcis c1b 0 "C1b ends with 0"
has "$T/c1b.out" 'the post pass on the boot that serves: NOT done' "C1b a log older than the container: not done"
log "2026-12-14T23:40:00Z prod-refs rc=0"
run c1c "$W"
has "$T/c1c.out" 'the post pass on the boot that serves: NOT done' "C1c a pass still writing (its last line is not the end): not done"
log "post done: health 200; steps failed or not run: 1; x"
run c1d "$W"
has "$T/c1d.out" 'the post pass on the boot that serves: NOT done' "C1d a step failed: not done"
rm -f "$D/w46/post44.log"
run c1e "$W"
has "$T/c1e.out" 'the post pass on the boot that serves: NOT done' "C1e no log: not done"
log "post done: health 200; steps failed or not run: 0; x"
mark
run c1f "$W"
has "$T/c1f.out" 'the gates: passed on this very file and tree \(mark: '"$YML_SHA $HEAD"'\)' "C1f the gates' mark with this yml and tree opens"
echo "$YML_SHA 0000000000" > "$D/w62/gates.done"
run c1g "$W"
has "$T/c1g.out" 'the gates: NOT passed on this file and tree' "C1g a mark made for another tree does not open"
rm -f "$D/w62/gates.done"
echo x >> "$T/tree/uncommitted"
run c2 "$W"
rcis c2 1 "C2 a dirty tree: refused"
has "$T/c2.out" 'ABORT: the tree is dirty' "C2 said so"
rm -f "$T/tree/uncommitted"
run c3 "$W" HEAD62=0000000000
rcis c3 1 "C3 another commit: refused"
has "$T/c3.out" 'ABORT: the tree is at '"$HEAD"', not at 0000000000' "C3 said so"
run c4 "$W" NOIMAGE=1
rcis c4 1 "C4 the image is missing: refused"
has "$T/c4.out" 'ABORT: the image vllm-jump-test:44d15cc4 is missing' "C4 said so"
run c5 "$W" OTHERS=1
rcis c5 1 "C5 another container: refused"
has "$T/c5.out" 'ABORT: another container runs: qwen-intel c2' "C5 said so"
run c6 "$W" SERVING=vllm-jump-test:44d15cc4
rcis c6 1 "C6 not production's image that serves: refused"
has "$T/c6.out" 'ABORT: the serving container is on vllm-jump-test:44d15cc4, not on vllm-jump-test:f8d35134' "C6 said so"
run c7 "$W" NOCHAIN=1
rcis c7 1 "C7 the nat chain is gone: refused"
has "$T/c7.out" 'ABORT: the nat DOCKER chain is gone' "C7 said so"
run c8 "$W" CODE=503
rcis c8 1 "C8 nothing serves: refused"
has "$T/c8.out" 'ABORT: nothing serves' "C8 said so"
run c9 "$W" BUSY=1
rcis c9 1 "C9 a driver or watcher runs: refused"
has "$T/c9.out" 'ABORT: 1 drivers or watchers run' "C9 said so"
echo other > "$D/bin2/trial-guard.sh"
run c10 "$W"
rcis c10 1 "C10 another guard: refused"
has "$T/c10.out" 'ABORT: bin2/trial-guard.sh is not the fixed guard' "C10 said so"
cp "$R/scripts/trial-guard.sh" "$D/bin2/"
echo other > "$D/bin2/second-boot.sh"
run c11 "$W"
rcis c11 1 "C11 another second-boot: refused"
has "$T/c11.out" 'ABORT: bin2/second-boot.sh is not the copy that ran on 2026-12-11' "C11 said so"
cp "$R/scripts/second-boot.sh" "$D/bin2/"
run c12 "$W" FORK62=
rcis c12 1 "C12 no tree named: refused"
has "$T/c12.out" 'set FORK62 to the tree of this window' "C12 the usage"
run c13 "$W" PROBES62=
rcis c13 1 "C13 no probes named: refused"
has "$T/c13.out" 'set PROBES62 to the probes of the boot' "C13 the usage"
CMD= run c14 "$W"
rcis c14 2 "C14 no subcommand: the usage"
rm -f "$D/baseline.tag"
run c15 "$W"
rcis c15 1 "C15 no baseline tag: refused"
echo nextbase-test > "$D/baseline.tag"

# ---- G go: the three things it demands, in order, before it starts anything
mark
CMD=go run g1 "$W"
rcis g1 1 "G1 go without the ready mark: refused"
has "$T/g1.out" 'ABORT: the ready mark is not there' "G1 said so"
lacks "$T/g1.out" 'starting the guard' "G1 nothing started"
touch "$D/w62/w62-ready"
rm -f "$D/w62/gates.done"
CMD=go run g2 "$W"
rcis g2 1 "G2 the gates not passed: refused"
has "$T/g2.out" 'ABORT: the gates have not passed on' "G2 said so"
lacks "$T/g2.out" 'starting the guard' "G2 nothing started"
mark
log "post done: health 200; steps failed or not run: 1; x"
CMD=go run g3 "$W"
rcis g3 1 "G3 the post pass not done on the boot that serves: refused"
has "$T/g3.out" 'ABORT: the post pass is not done on the boot that serves' "G3 said so"
lacks "$T/g3.out" 'starting the guard' "G3 nothing started"
log "post done: health 200; steps failed or not run: 0; x"
CMD=go run g4 "$W"
rcis g4 1 "G4 every gate passed: the start is the last thing (the stub setsid starts nothing, so go stops there)"
has "$T/g4.out" 'go: the requests running now 0' "G4 the idle read"
has "$T/g4.out" 'starting the guard of the window \(grace 1800 s\)' "G4 the guard is what it starts first"
has "$T/g4.out" 'ABORT: the guard did not start' "G4 and stops when it did not"
lacks "$T/g4.out" 'starting the window' "G4 the window is not started without the guard"

# ---- E the env file beside the wrapper: read before the defaults
mkdir -p "$T/kit2"; cp "$K/w62.sh" "$T/kit2/"
printf 'PROBES62=%s\n' "'echo from-the-env-file'" > "$T/kit2/w62.env"
run e1 "$T/kit2/w62.sh"
rcis e1 0 "E1 ends with 0"
has "$T/e1.out" '  echo from-the-env-file$' "E1 the probes come from w62.env"
has "$T/e1.out" "w62.env: PROBES62='echo from-the-env-file';" "E1 check prints the env file"
[ "$(sha256sum "$T/kit2/w62.sh" | cut -c1-16)" = "$(sha256sum "$K/w62.sh" | cut -c1-16)" ]; check $? "E1 the env file is not written"
# E2 the kit as it is: its env file names the tree of the first window, and that is what the wrapper checks
run e2 "$K/w62.sh"
has "$T/e2.out" 'ABORT: the tree is at , not at 8315dd3703' "E2 the kit's env file is read before the defaults"

# ---- S the structure
for f in w62.sh w62-go.sh; do bash -n "$K/$f"; check $? "S bash -n $f"; done
/usr/bin/grep -qE 'w62-ready' "$K/w62-go.sh"; check $? "S w62-go.sh makes the ready mark w62.sh go reads"
/usr/bin/grep -qE '\-f "\$W/w62-ready"' "$K/w62.sh"; check $? "S w62.sh go needs that mark"
/usr/bin/grep -qE 'posted \|\| fail' "$K/w62.sh"; check $? "S go needs the post pass"
/usr/bin/grep -qE 'gated \|\| fail' "$K/w62.sh"; check $? "S go needs the gates"
/usr/bin/grep -qE 'guard62\.on' "$K/w62.sh"; check $? "S the guard has its own names"
/usr/bin/grep -qE 'PROD_REFS="\$\{POST62-bash \$D/post44\.sh\}"' "$K/w62.sh"; check $? "S after the restore the whole post pass runs"
lacks "$K/w62.sh" 'docker rmi' "S nothing removes an image"
( . "$K/w62.env" && [ -n "${FORK62:-}" ] && [ "$(echo "$HEAD62" | /usr/bin/grep -cE '^[0-9a-f]{10}$')" = 1 ] && [ "$(echo "$BASE62" | /usr/bin/grep -cE '^[0-9a-f]{40}$')" = 1 ] && [ "$(echo "$PROBES62" | /usr/bin/grep -c .)" -ge 2 ] ); check $? "S w62.env names the tree, its commit, the base and the probes"
lacks "$K/w62.env" 'api[_-]?key|bearer|secret' "S w62.env carries no key"
( . "$K/w62.env" && [ "$FORK62" = /root/src/vllm-jump/trial-64 ] && [ "$HEAD62" = 8315dd3703 ] \
    && [ "$IMAGE62" = vllm-jump-test:44d15cc4 ] && [ -z "${YML2:-}" ] && [ -z "${POST62:-}" ] ); check $? "S w62.env names the fix tree, its commit, the image; the gated config and the post pass by default"
( . "$K/w62.env" && [ "$(echo "$PROBES62" | /usr/bin/grep -c .)" = 5 ] \
    && [ "$(echo "$PROBES62" | sed -n 1p | /usr/bin/grep -cE '^DC_SALT=15110001 bash /root/qwen38fn/runs/jump-next/scripts/probes/decode-consistency.sh trial64-a 150$')" = 1 ] \
    && [ "$(echo "$PROBES62" | sed -n 2p | /usr/bin/grep -cE '^DC_SALT=15110101 bash /root/qwen38fn/runs/jump-next/scripts/probes/decode-consistency.sh trial64-b 150$')" = 1 ] \
    && [ "$(echo "$PROBES62" | sed -n 3p | /usr/bin/grep -cE '^cd /root/qwen38fn/runs/jump-next && python3 -I scripts/probes/decode-consistency.py --compare dc-prod-shape4-20261215T080325Z-a.json dc-trial64-a.json$')" = 1 ] \
    && [ "$(echo "$PROBES62" | sed -n 4p | /usr/bin/grep -cE '^bash /root/qwen38fn/runs/jump-next/scripts/probes/hermes-raw.sh trial64 200$')" = 1 ] \
    && [ "$(echo "$PROBES62" | sed -n 5p | /usr/bin/grep -cE '^bash /root/qwen38fn/runs/jump-next/scripts/probes/hermes-probe.sh 120 120$')" = 1 ] ); check $? "S the five probes in their order: the reading with production's salts, one with a fresh base, the comparison, Hermes raw, the parser probe"
/usr/bin/grep -qE 'DRY=1 bash "\$D/bin2/second-boot\.sh"' "$K/w62.sh"; check $? "S check asks second-boot.sh for its DRY plan"
/usr/bin/grep -qE 'BASE_TRIAL="\$D/bin/base-trial\.sh"' "$K/w62.sh"; check $? "S base-trial.sh of the trial directory is what second-boot.sh reads"

# ---- R three broken copies must get past the check they lost
mkdir -p "$T/broken"
python3 -I - "$K/w62.sh" "$T/broken" <<'P'
import sys
src = open(sys.argv[1]).read(); out = sys.argv[2]
def write(name, s):
    assert s != src, name
    open(f"{out}/{name}", "w").write(s)
write("no-dirty.sh", src.replace(' || fail "the tree is dirty"', ' || :', 1))
write("gated-always.sh", src.replace('gated() { [ "$(cat "$W/gates.done" 2>/dev/null)" = "$YML_SHA $FORK_HEAD" ]; }', 'gated() { true; }', 1))
write("posted-always.sh", src.replace('case "${1:-}" in', 'posted() { true; }\ncase "${1:-}" in', 1))
P
[ -f "$T/broken/no-dirty.sh" ] && [ -f "$T/broken/gated-always.sh" ] && [ -f "$T/broken/posted-always.sh" ]; check $? "R the three broken copies are made"
log "post done: health 200; steps failed or not run: 0; x"
echo x >> "$T/tree/uncommitted"
run r1 "$T/broken/no-dirty.sh"
rcis r1 0 "R1 without the dirty check a dirty tree passes (the check is what refused it)"
rm -f "$T/tree/uncommitted"
touch "$D/w62/w62-ready"; rm -f "$D/w62/gates.done"
CMD=go run r2 "$T/broken/gated-always.sh"
has "$T/r2.out" 'starting the guard of the window' "R2 without the gates' mark go starts the guard"
log "post done: health 200; steps failed or not run: 1; x"
CMD=go run r3 "$T/broken/posted-always.sh"
has "$T/r3.out" 'ABORT: the gates have not passed' "R3 without the post-pass mark go comes to the gates (the post pass failed here)"
mark
CMD=go run r4 "$T/broken/posted-always.sh"
has "$T/r4.out" 'starting the guard of the window' "R4 and with the gates passed it starts the guard on a failed post pass"
CMD=go run r5 "$W"
has "$T/r5.out" 'ABORT: the post pass is not done on the boot that serves' "R5 the intact wrapper refuses the same state"
echo "diag65-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
