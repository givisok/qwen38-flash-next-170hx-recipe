#!/bin/bash
# prod-refs-mock-test.sh <prod-refs.sh> - the references script on stubs, on
# any machine (no rig, no server): the four probes in order with their
# arguments, the filter on their output, a failed probe, the budget, and the
# refusals (production not serving, another image serving, a missing
# directory). `curl` and `docker` are stubs first on the PATH.
# usage: tests/prod-refs-mock-test.sh scripts/prod-refs.sh
# Exit status 0 when every scenario passes. About a second.
R=$(readlink -f "${1:?prod-refs.sh}")
T=$(mktemp -d /tmp/prodrefs-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }
lacks() { if /usr/bin/grep -qE "$2" "$1" 2>/dev/null; then check 1 "$3"; else check 0 "$3"; fi; }
declare -F has > /dev/null && [ -f "$R" ] || { echo "usage: $0 <prod-refs.sh>"; exit 2; }

# ---- the stand-ins
mkdir -p "$T/stubs" "$T/probes"
printf '#!/bin/bash\necho "${CODE:-200}"\n' > "$T/stubs/curl"
printf '#!/bin/bash\necho "${IMG:-img:prod}"\n' > "$T/stubs/docker"
chmod +x "$T/stubs/curl" "$T/stubs/docker"
for p in retention-branch hermes-probe interleave-probe hermes-raw; do
  cat > "$T/probes/$p.sh" <<EOF
#!/bin/bash
echo "\$(basename "\$0") \$* YML=\${YML:-}" >> "$T/calls"
echo "## config: the line the header of the real probe names the yml with"
echo "Authorization: Bearer fixture-value-1"      # a short stand-in: not shaped like a token
echo "   86 x parsed: get_weather city='Paris' ncalls=1"
[ -f "$T/rc-$p" ] && exit 3
exit 0
EOF
  chmod +x "$T/probes/$p.sh"
done
calls() { /usr/bin/grep -c . "$T/calls" 2>/dev/null || echo 0; }
reset() { rm -rf "$T/out" "$T/calls" "$T"/rc-*; mkdir -p "$T/out"; : > "$T/stdout"; }   # the trial directory exists, as on the rig
run() {  # rest = the environment of the run; the script gets the out directory and, as the 2nd argument, $YMLARG
  ( cd "$T" && env PATH="$T/stubs:$PATH" PROBES_DIR="$T/probes" ENV_FILE="$T/no-such-env" RUN=/nonexistent "$@" \
      bash "$R" "$T/out" ${YMLARG:-} ) > "$T/stdout" 2>&1
}

# ---- R1 the four probes in order, with their arguments; the output filtered
reset; YMLARG=/tmp/x/yml; run
rc=$?
check $([ "$rc" = 0 ] && echo 0 || echo 1) "R1 the run ends with 0 (rc=$rc)"
check $([ "$(calls)" = 4 ] && echo 0 || echo 1) "R1 four probes ran ($(calls))"
check $([ "$(/usr/bin/grep -n . "$T/calls" | cut -d: -f2- | tr '\n' '|')" = "retention-branch.sh prod-ref YML=/tmp/x/yml|hermes-probe.sh 120 120 YML=|interleave-probe.sh prod 11 YML=|hermes-raw.sh prod 200 YML=|" ] && echo 0 || echo 1) \
  "R1 in order: retention (prod-ref, the given yml), hermes 120 120, interleave prod 11, hermes-raw prod 200 ($(cut -d' ' -f1-3 "$T/calls" | tr '\n' ';'))"
for n in retention hermes interleave hermes-raw; do
  check $([ -s "$T/out/prod-$n.out" ] && echo 0 || echo 1) "R1 prod-$n.out is written"
  has "$T/out/prod-$n.out" "86 x parsed" "R1 prod-$n.out keeps a result line"
  lacks "$T/out/prod-$n.out" "fixture-value-1" "R1 prod-$n.out has no bearer value"
done
check $([ -z "$(ls "$T"/out/*.raw 2>/dev/null)" ] && echo 0 || echo 1) "R1 the raw outputs are removed"
has "$T/out/prod-refs.log" "Z the references on production: image img:prod$" "R1 the log names the image"
has "$T/out/prod-refs.log" "probe retention rc=0" "R1 the log has the retention probe's line"
has "$T/out/prod-refs.log" "probe hermes-raw rc=0" "R1 the log has the hermes-raw probe's line"
has "$T/out/prod-refs.log" "the references are taken in [0-9]+ s" "R1 the log's last line says they are taken"
check $([ "$(stat -c %a "$T/out/prod-hermes.out")" = 600 ] && echo 0 || echo 1) "R1 the outputs are mode 600"

# ---- R2 a failed probe is reported, the others run
reset; touch "$T/rc-hermes-probe"; run
check $([ "$?" = 0 ] && [ "$(calls)" = 4 ] && echo 0 || echo 1) "R2 a failed probe does not stop the rest (rc, $(calls) probes)"
has "$T/out/prod-refs.log" "probe hermes rc=3" "R2 the log shows rc=3"
has "$T/out/prod-refs.log" "probe interleave rc=0" "R2 the next probe ran"

# ---- R3 the budget is over before the first probe: all skipped
reset; run BUDGET=0
check $([ "$?" = 0 ] && [ "$(calls)" = 0 ] && echo 0 || echo 1) "R3 BUDGET=0: no probe runs"
check $([ "$(/usr/bin/grep -c 'skipped: the budget is over' "$T/out/prod-refs.log")" = 4 ] && echo 0 || echo 1) "R3 the log says so four times"

# ---- R4 production is not serving: refused, nothing run
reset; run CODE=000
check $([ "$?" = 1 ] && [ "$(calls)" = 0 ] && echo 0 || echo 1) "R4 not serving: the script refuses and runs no probe"
has "$T/out/prod-refs.log" "ABORT: production is not serving" "R4 the log says why"

# ---- R5 another image serves (a kept candidate): refused when PROD_IMAGE is given
reset; run IMG=img:candidate PROD_IMAGE=img:prod
check $([ "$?" = 1 ] && [ "$(calls)" = 0 ] && echo 0 || echo 1) "R5 another image: refused, no probe"
has "$T/out/prod-refs.log" "ABORT: the serving container is on img:candidate, not on img:prod" "R5 the log names both images"
reset; run IMG=img:candidate
check $([ "$?" = 0 ] && [ "$(calls)" = 4 ] && echo 0 || echo 1) "R5 without PROD_IMAGE the image is not judged: the probes run"

# ---- R6 no directory to write to
reset; rm -rf "$T/out"; ( cd "$T" && env PATH="$T/stubs:$PATH" bash "$R" "$T/no-such-dir" > "$T/stdout" 2>&1 ); rc=$?
check $([ "$rc" = 1 ] && echo 0 || echo 1) "R6 a missing directory: rc=1 (rc=$rc)"
has "$T/stdout" "ABORT: missing directory" "R6 said on stdout"

# ---- R7 the default yml is production's
reset; ( cd "$T" && env PATH="$T/stubs:$PATH" PROBES_DIR="$T/probes" ENV_FILE="$T/no-such-env" RUN=/r bash "$R" "$T/out" > "$T/stdout" 2>&1 )
has "$T/calls" "^retention-branch.sh prod-ref YML=/r/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml$" "R7 the retention probe is given production's yml"

# ---- R8 the probes directory is missing
reset; mkdir -p "$T/out"; ( cd "$T" && env PATH="$T/stubs:$PATH" PROBES_DIR="$T/no-such-probes" ENV_FILE="$T/no-such-env" RUN=/r bash "$R" "$T/out" > "$T/stdout" 2>&1 ); rc=$?
check $([ "$rc" = 1 ] && echo 0 || echo 1) "R8 a missing probes directory: rc=1 (rc=$rc)"
has "$T/out/prod-refs.log" "ABORT: missing probes directory" "R8 the log says which"

echo "PROD-REFS MOCK: $ok ok, $bad failed ($((ok + bad)) checks)"
[ "$bad" = 0 ]
