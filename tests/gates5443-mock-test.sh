#!/bin/bash
# gates5443-mock-test.sh - the pre-flight of the trial of 2026-12-17
# (runs/trial-5443-20261216/gates5443.sh and gpu5443-guard.sh) on fixtures:
# gates5443.sh on a stand-in docker, curl and pgrep (git and sha256sum are
# real) - both gates pass and the mark is written with the config's sha16 and
# the tree's commit; the two containers as they are run (the order, the
# memory, the tree, the models, the config and the gate script mounted
# read-only, the candidate's image, GPU 1, the inner script, the env file
# filtered from the serving container's VLLM_* variables); one gate failing
# (each); and the refusals before anything runs. The gate logs are lines the
# real gate scripts print. gpu5443-guard.sh is read structurally: the script
# of 2026-12-15 with this trial's names only, and gates5443.sh's gates() is
# w62.sh's to the byte except one text. Nothing here touches a server, docker
# or the rig. On any machine, a few seconds.
#   usage: tests/gates5443-mock-test.sh [the kit directory]
set -u
K=$(readlink -f "${1:-$(dirname "$0")/../runs/trial-5443-20261216}")
R=$(dirname "$(dirname "$(readlink -f "$0")")")
T=$(mktemp -d /tmp/gates5443-mock.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }
has_line() { grep -qxF -- "$2" "$1" 2>/dev/null; }   # $1 = a file of lines, $2 = the line (one argument of the run per line)
after() { grep -A1 -xF -- "$2" "$1" | tail -n 1; }    # the line that follows $2 in the file of lines $1
mk() {  # $1 = name: a rig where everything is in place
  local c=$T/$1 h
  mkdir -p "$c/run/kit/bin" "$c/w" "$c/stubs" "$c/fork" "$c/jump-next"
  echo x > "$c/run/kit/bin/jump-config-check.py"; echo x > "$c/run/kit/bin/jump-modelcheck.py"
  echo 'model: /models/fixture' > "$c/cfg.yml"
  echo 200 > "$c/health"; echo vllm-jump-test:f8d35134 > "$c/img"
  git -C "$c/fork" init -q >/dev/null 2>&1
  git -C "$c/fork" -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m fixture
  # the stand-ins
  printf '#!/bin/bash\ncat "%s/health" 2>/dev/null || echo 200\n' "$c" > "$c/stubs/curl"
  printf '#!/bin/bash\ncat "%s/drivers" 2>/dev/null || echo 0\n' "$c" > "$c/stubs/pgrep"
  printf '#!/bin/bash\nexec /usr/bin/timeout "$@"\n' > "$c/stubs/timeout"
  cat > "$c/stubs/docker" <<EOF
#!/bin/bash
c=$c
case "\$1" in
  inspect)
    case "\$*" in
      *Config.Env*) printf 'PATH=/usr/local/bin:/usr/bin\\nVLLM_KEEP=1\\nVLLM_ENABLE_CUDA=1\\nVLLM_LONG=%s\\nVLLM_API=%s\\nHOME=/root\\n' "\$(printf 'x%.0s' \$(seq 1 130))" "\$(printf 'k%.0s' \$(seq 1 60))" ;;
      *Config.Image*) cat "\$c/img" ;;
    esac ;;
  image) [ -f "\$c/noimage" ] && exit 1; exit 0 ;;
  ps) echo id1; [ -f "\$c/others" ] && echo id2 ;;
  run)
    g=""
    for a in "\$@"; do case "\$a" in *jump-config-check.py*) g=config ;; *jump-modelcheck.py*) g=model ;; esac; done
    printf '%s\\n' "\$@" > "\$c/run-\$g.args"
    e=\$(grep -A1 -xF -- '--env-file' "\$c/run-\$g.args" | tail -n 1); cp "\$e" "\$c/envfile.\$g"; stat -c %a "\$e" > "\$c/envmode.\$g"
    if [ -f "\$c/fail-\$g" ]; then
      echo "error: the model of this tree cannot take one of the layer types the config ends with"
      echo "error: the api-key was not accepted"
      exit 1
    fi
    echo "error: the api-key was not accepted"   # a line the summary must not carry
    if [ "\$g" = config ]; then
      echo "parser: every key accepted; engine args of type EngineArgs"
      echo "layer types      ok: every layer type is known to this tree (12 files of vllm/ and csrc/)"
    else
      echo "engine config built: model /models/fixture"
      echo "TARGET MODEL BUILT in 61 s: Qwen4ExpForCausalLM, 180,000,000,000 stored weight elements on meta device"
      echo "DRAFT MODEL BUILT in 3 s: Qwen3NextDraftModel, 1,000,000,000 stored weight elements on meta device"
    fi
    exit 0 ;;
  *) echo "docker stub: unknown command \$1" >&2; exit 2 ;;
esac
EOF
  chmod +x "$c/stubs/"*
  echo "$c"
}
go() {  # $1 = the case's directory, $2.. = assignments; prints rc
  local c=$1; shift; local rc
  env RUN=$c/run D=$c/run/kit W=$c/w FORK=$c/fork FORK_HEAD=$(git -C "$c/fork" rev-parse --short=10 HEAD) \
    IMAGE=vllm-jump-test:5443de9e YML2=$c/cfg.yml PATH="$c/stubs:$PATH" "$@" bash "$K/gates5443.sh" > "$c/out" 2>&1 < /dev/null
  echo $?
}
SHA=$(printf 'model: /models/fixture\n' | sha256sum | cut -c1-16)

echo "== 1 both gates pass: the mark, the words"
c=$(mk pass); h=$(git -C "$c/fork" rev-parse --short=10 HEAD); b=$(git -C "$c/fork" branch --show-current)
rc=$(go $c)
check "rc 0" test "$rc" = 0
check "the mark: the config's sha16 and the tree's commit" test "$(cat $c/w/gates.done 2>/dev/null)" = "$SHA $h"
grepq "gates on cfg\.yml \(sha16 $SHA\), image vllm-jump-test:5443de9e, the tree $c/fork at $h on $b, beside vllm-jump-test:f8d35134" $c/out; check "said on what it runs" test $? = 0
grepq "gate config rc=0 :: layer types      ok: every layer type is known to this tree \(12 files of vllm/ and csrc/\);$" $c/out; check "the config gate's line" test $? = 0
grepq "gate model rc=0 :: TARGET MODEL BUILT in 61 s: Qwen4ExpForCausalLM, 180,000,000,000 stored weight elements on meta device;DRAFT MODEL BUILT in 3 s: Qwen3NextDraftModel, 1,000,000,000 stored weight elements on meta device;$" $c/out; check "the model gate's line" test $? = 0
check "a line with the key's name is not carried into the summary" notgrepq "api-key" $c/out
grepq "gates: config rc=0, model rc=0 - passed on sha16 $SHA, the tree $h$" $c/out; check "the last word" test $? = 0
check "the config gate ran first" test "$(grep -oE 'gate (config|model) rc=' $c/out | head -n 1)" = "gate config rc="
check "the config gate: 4g" test "$(after $c/run-config.args --memory)" = 4g
check "the model gate: 6g" test "$(after $c/run-model.args --memory)" = 6g
for g in config model; do
  s=jump-$([ $g = config ] && echo config-check || echo modelcheck).py
  check "$g: the tree mounted read-only at /src" has_line $c/run-$g.args "$c/fork:/src:ro"
  check "$g: the models" has_line $c/run-$g.args "/home/models:/models:ro"
  check "$g: the very config" has_line $c/run-$g.args "$c/cfg.yml:/extra/stack.yml:ro"
  check "$g: its gate script" has_line $c/run-$g.args "$c/run/kit/bin/$s:/extra/$s:ro"
  check "$g: the candidate's image" has_line $c/run-$g.args vllm-jump-test:5443de9e
  check "$g: GPU 1" has_line $c/run-$g.args "device=1"
  check "$g: no network, removed after, 8 cpus, bash" test "$(grep -cxE -- '--network|none|--rm|--cpus|8|--entrypoint|bash' $c/run-$g.args)" = 7
  check "$g: the env file was the container's: mode 600" test "$(cat $c/envmode.$g)" = 600
  check "$g: the env keeps a short VLLM_ variable" grepq '^VLLM_KEEP=1$' $c/envfile.$g
  check "$g: and one of 60 characters" grepq '^VLLM_API=kkkkkkkkkk' $c/envfile.$g
  check "$g: not CUDA's" notgrepq '^VLLM_ENABLE_CUDA=' $c/envfile.$g
  check "$g: not one of 130 characters" notgrepq '^VLLM_LONG=' $c/envfile.$g
  check "$g: not what is not VLLM_" notgrepq '^(PATH|HOME)=' $c/envfile.$g
  check "$g: the env file is gone after" test -z "$(ls $c/gates-*.env 2>/dev/null)"
  check "$g: one gate log, mode 600" test "$(ls $c/w/gate-$g-*.log 2>/dev/null | wc -l)" = 1 -a "$(stat -c %a $c/w/gate-$g-*.log)" = 600
done
check "the inner script runs the gate script on the config" grepq "python3 /extra/jump-config-check\.py /extra/stack\.yml" $c/run-config.args
check "the inner script overlays the tree on the image's package" grepq "tar -C /src/vllm --exclude=.git -cf - \. \| tar -C /work/vllm -xf -" $c/run-config.args
check "the inner script works in /work" grepq "cd /work; export PYTHONPATH=/work" $c/run-model.args
c=$(mk knobs)
rc=$(go $c SELF_GPU=2 MODELS_DIR=/mnt/models)
check "knobs: rc 0" test "$rc" = 0
check "knobs: GPU 2" has_line $c/run-config.args "device=2"
check "knobs: another models dir" has_line $c/run-model.args "/mnt/models:/models:ro"

echo "== 2 one gate fails: no mark, a stale one removed, rc 1"
for g in config model; do
  c=$(mk fail-$g); touch $c/fail-$g; echo "stale stale" > $c/w/gates.done
  rc=$(go $c)
  check "$g fails: rc 1" test "$rc" = 1
  check "$g fails: the stale mark is removed" test ! -e $c/w/gates.done
  check "$g fails: said so" grepq "ABORT: gates: config rc=$([ $g = config ] && echo 1 || echo 0), model rc=$([ $g = model ] && echo 1 || echo 0) - not passed, the trial must not start tonight on this yml" $c/out
  check "$g fails: the gate's error line is in the summary, the key's name is not" grepq "gate $g rc=1 :: error: the model of this tree cannot take one of the layer types the config ends with;$" $c/out
  check "$g fails: the other gate still ran" test -e $c/run-$([ $g = config ] && echo model || echo config).args
done

echo "== 3 the refusals: nothing runs"
for case in "down|echo down > \$c/health|nothing serves" "cand|echo vllm-jump-test:5443de9e > \$c/img|the serving container is on vllm-jump-test:5443de9e, not on production's image" "others|touch \$c/others|another container runs" "drivers|echo 2 > \$c/drivers|2 driver\(s\) or watcher\(s\) of a trial, a window or the watch run" "dirty|echo x > \$c/fork/uncommitted|the tree is dirty" "noimage|touch \$c/noimage|the image vllm-jump-test:5443de9e is missing" "nocfg|rm \$c/cfg.yml|the config .*cfg\.yml is missing" "noscript|rm \$c/run/kit/bin/jump-modelcheck\.py|bin has no jump-modelcheck\.py"; do
  name=${case%%|*}; rest=${case#*|}; cmd=${rest%%|*}; why=${rest#*|}
  c=$(mk no-$name); eval "$cmd"
  rc=$(go $c)
  check "$name: rc 1" test "$rc" = 1
  check "$name: the reason" grepq "ABORT: $why" $c/out
  check "$name: no container was run" test -z "$(ls $c/run-*.args 2>/dev/null)"
done
c=$(mk no-head); git -C "$c/fork" -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m second
rc=$(go $c FORK_HEAD=0000000000)
check "another head: rc 1" test "$rc" = 1
check "another head: the reason" grepq "ABORT: the tree is at $(git -C "$c/fork" rev-parse --short=10 HEAD), not at 0000000000" $c/out

echo "== 4 structurally: gates() is w62.sh's except one text; the GPU guard is gpu64-guard.sh with this trial's names"
out=$(python3 -I - "$R/runs/diag-65-20261215/w62.sh" "$K/gates5443.sh" "$R/runs/trial-64-20261215/gpu64-guard.sh" "$K/gpu5443-guard.sh" <<'PY'
import sys
from pathlib import Path
def func(text):
    lines = text.split("\n")
    a = next(i for i, l in enumerate(lines) if l.startswith("gates() {"))
    b = next(i for i in range(a + 1, len(lines)) if lines[i] == "}")
    return "\n".join([lines[a].split("  #")[0]] + lines[a + 1:b + 1])   # the body, and the first line without its comment
old, new = func(Path(sys.argv[1]).read_text()), func(Path(sys.argv[2]).read_text())
a = "not passed, the window will not start on this yml"
b = "not passed, the trial must not start tonight on this yml"
out = "GATES-SAME" if old.count(a) == 1 and old.replace(a, b) == new else "GATES-DIFFERENT"
def body(p):
    return p.read_text()[p.read_text().index("set -u\n"):]
o, n = body(Path(sys.argv[3])), body(Path(sys.argv[4]))
for a, b in (("F=${F:-/root/src/vllm-jump/trial-64}", "F=${F:-/root/src/vllm-jump/watch-20261215-fork}"),
             ("HEAD64=${HEAD64:-8315dd3703}", "HEAD64=${HEAD64:-29319c7f57}"),
             ("IMG=vllm-jump-test:44d15cc4", "IMG=${IMG:-vllm-jump-test:5443de9e}"),
             ("gpu-fork-hc-small-m-sm80-trial64-", "gpu-fork-hc-small-m-sm80-trial5443-"),
             ('tee -a "$D/gpu64-guard.out"', 'tee -a "$D/gpu5443-guard.out"')):
    assert o.count(a) == 1, a
    o = o.replace(a, b)
if o != n:
    import difflib
    print("\n".join(difflib.unified_diff(o.split("\n"), n.split("\n"), "old", "new", lineterm="", n=0)))
print(out)
print("GUARD-SAME" if o == n else "GUARD-DIFFERENT")
PY
)
mapfile -t same <<< "$out"
check "gates(): w62.sh's to the byte except one text" test "${same[0]:-}" = "GATES-SAME"
check "the GPU guard: gpu64-guard.sh with this trial's names only" test "${same[1]:-}" = "GUARD-SAME"
bash -n "$K/gates5443.sh"; check "S bash -n gates5443.sh" test $? = 0
bash -n "$K/gpu5443-guard.sh"; check "S bash -n gpu5443-guard.sh" test $? = 0

echo "gates5443-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
