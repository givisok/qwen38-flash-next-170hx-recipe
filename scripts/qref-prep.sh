#!/bin/bash
# Repo copy of the rig's /root/qwen38fn/runs/nd/fix/qref-prep.sh (paths inside are the rig's).
# qref-prep.sh - build the reference evening's files on CT 101, on disk only (no switch):
# two candidate ymls under configs/ (from the production yml; its key lines are copied, never
# printed), three arm launchers and one boot-made-to-fail launcher under runs/nd/ (from the
# production launcher), then show what differs. Preconditions: no switch running, production
# in its usual state. Prints "PREP OK" at the end.
set -u
RUN=/root/qwen38fn
cd $RUN
F='api[_-]?key|secret|password|bearer'
fail() { echo "PREP FAILED: $*"; exit 1; }
[ "$(pgrep -fc 'switch-to.sh')" = 0 ] || fail "a switch is running"
[ "$(sha256sum run-qwen38fn-jump.sh | cut -c1-16)" = d2a05ac4eacd5b4c ] || fail "the production launcher is not the committed one"
[ "$(sha256sum configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml | cut -c1-16)" = 1e44a8e476a768c8 ] || fail "the production yml changed"
[ -z "$(git -C /root/src/vllm-jump/develop-next status --porcelain)" ] || fail "the fork tree is dirty"
[ "$(git -C /root/src/vllm-jump/develop-next rev-parse --short=10 HEAD)" = a2184930ac ] || fail "the fork tree is not a2184930ac"
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || fail "production does not answer"

python3 -I - <<'PYPREP'
import pathlib

run = pathlib.Path("/root/qwen38fn")
yml = (run / "configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml").read_text()
launcher = (run / "run-qwen38fn-jump.sh").read_text()


def once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


head_y = """# CANDIDATE for the reference evening of 2026-12-07 (runs/reference-evening-20261207.txt) - NOT for serving.
"""
# Y: the production yml without the YaRN override - the checkpoint's own rope (rope_type default,
#    native 262,144). max-model-len stays 1,048,576 so the teacher-forced corpora score in full;
#    positions past 262,144 are extrapolation there and are not read.
start = yml.index("    rope_parameters:\n")
end = yml.index("      mrope_section: [11, 11, 10]\n") + len("      mrope_section: [11, 11, 10]\n")
block = yml[start:end]
assert block.count("rope_type: yarn") == 1 and block.count("\n") == 8, block.count("\n")
y = yml[:start] + yml[end:]
assert "rope_type: yarn" not in y and "factor: 4.0" not in y
y = head_y + """# = jump-1m-fp8-ssmbf16-mtp4-ngram.yml without the hf-overrides rope_parameters block (YaRN x4):
# the checkpoint's own rope (rope_type default, native 262,144). max-model-len stays 1,048,576 so the
# teacher-forced corpora score in full; positions past 262,144 are extrapolation there and are not read.
""" + y
(run / "configs/qref-yarn-off.yml").write_text(y)

# R: the production yml with a BF16 KV cache (Q is BF16 there too)
r = once(yml, "kv-cache-dtype: fp8_e4m3\n", "kv-cache-dtype: auto\n")
r = head_y + """# = jump-1m-fp8-ssmbf16-mtp4-ngram.yml with kv-cache-dtype auto (a BF16 KV cache; Q in BF16 there).
# Served by runs/nd/qref-R.sh, which also turns the int8 PP hop off.
""" + r
(run / "configs/qref-bf16kv.yml").write_text(r)

shebang, body = launcher.split("\n", 1)
assert shebang.startswith("#!"), shebang
head_l = shebang + "\n# CANDIDATE for the reference evening of 2026-12-07 - NOT for serving.\n"
cfg = "CONFIG=${CONFIG:-$PWD/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml}\n"
hop = "PP_INT8_HOP=${PP_INT8_HOP:-1}"
(run / "runs/nd/qref-H.sh").write_text(
    head_l + "# = run-qwen38fn-jump.sh with the int8 PP handoff off (PP_INT8_HOP default 0); its yml as production.\n"
    + once(body, hop + "        #", "PP_INT8_HOP=${PP_INT8_HOP:-0}        #"))
(run / "runs/nd/qref-Y.sh").write_text(
    head_l + "# = run-qwen38fn-jump.sh with configs/qref-yarn-off.yml (no YaRN override); everything else as production.\n"
    + once(body, cfg, "CONFIG=${CONFIG:-$PWD/configs/qref-yarn-off.yml}\n"))
(run / "runs/nd/qref-R.sh").write_text(
    head_l + "# = run-qwen38fn-jump.sh with configs/qref-bf16kv.yml (BF16 KV cache) and the int8 PP handoff off.\n"
    + once(once(body, cfg, "CONFIG=${CONFIG:-$PWD/configs/qref-bf16kv.yml}\n"), hop + "        #",
           "PP_INT8_HOP=${PP_INT8_HOP:-0}        #"))

# a boot made to fail: the test of switch-to.sh's dead-engine rule
(run / "runs/nd/qref-fail.sh").write_text("""#!/bin/bash
# A BOOT MADE TO FAIL - the test of switch-to.sh's DEAD_LINE rule (2026-12-07): a container of the
# serving name that logs the API process's line for an engine dead in its start-up (twice, 20 s
# apart, as its retries do) and never serves. No GPU, no port, no restart policy, nothing mounted.
BASE=${BASE:-f8d35134050854e7f3fabae9d16a070d98132e05}
IMAGE=${IMAGE:-vllm-jump-test:f8d35134}
FORK=${FORK:-/root/src/vllm-jump/develop-next}
NAME=${NAME:-qwen-intel}
docker rm -f "$NAME" 2>/dev/null || true
exec docker run -d --pull=never --name "$NAME" --entrypoint bash "$IMAGE" -c '
  echo "(APIServer pid=1) ERROR mock: an engine dead in its start-up, attempt 1"
  echo "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}"
  sleep 20
  echo "(APIServer pid=1) ERROR mock: an engine dead in its start-up, attempt 2"
  echo "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}"
  sleep 900
'
""")
print("written: configs/qref-yarn-off.yml configs/qref-bf16kv.yml runs/nd/qref-{H,Y,R,fail}.sh")
PYPREP
[ $? = 0 ] || fail "the generator stopped"
for f in runs/nd/qref-H.sh runs/nd/qref-Y.sh runs/nd/qref-R.sh runs/nd/qref-fail.sh; do bash -n "$f" || fail "$f does not parse"; done
echo "== candidate ymls against the production one (secret-looking lines left out of the print)"
for y in qref-yarn-off qref-bf16kv; do
  f=configs/$y.yml
  echo "-- $f: $(sha256sum $f | cut -c1-16), $(wc -l < $f) lines (production $(wc -l < configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml)); key lines identical to production: $(diff <(grep -iE "$F" configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml) <(grep -iE "$F" $f) > /dev/null && echo yes || echo NO)"
  diff <(grep -viE "$F" configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml) <(grep -viE "$F" $f) | cut -c1-150
done
echo "== arm launchers against the production launcher (changed lines only)"
for l in qref-H qref-Y qref-R; do
  f=runs/nd/$l.sh
  echo "-- $f: $(sha256sum $f | cut -c1-16); $(diff run-qwen38fn-jump.sh $f | grep -E '^[<>]' | grep -vE '^[<>] # (CANDIDATE|= run-qwen38fn)' | sed -E 's/ {2,}/ /g' | tr '\n' ' ' | cut -c1-330)"
done
echo "== defaults switch-to.sh reads from each launcher"
for l in qref-fail qref-H qref-Y qref-R; do
  for v in BASE IMAGE FORK; do printf '%s ' "$(sed -nE "s/^$v=\\\$\\{$v:-([^}]*)\\}.*/\\1/p" runs/nd/$l.sh | head -n 1)"; done
  echo " <- $l"
done | cut -c1-200
echo "PREP OK"
