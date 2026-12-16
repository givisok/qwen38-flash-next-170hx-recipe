#!/bin/bash
# trial5443-go-mock-test.sh [the kit directory] - the wrappers of the trial
# of 2026-12-17 on a stand-in bash (runs/trial-5443-20261216): each hands its
# knob to the script of the 12-14 kit by path and execs it with no argument of
# its own; a grace or a deadline given from outside is kept, the image is
# always the candidate's. The launcher trial5443.sh is the kit's trial44.sh
# with four lines changed and a new header: made again from the repository's
# copy, it is the same file to the byte. On any machine, a second.
# usage: tests/trial5443-go-mock-test.sh runs/trial-5443-20261216
K=$(readlink -f "${1:-$(dirname "$0")/../runs/trial-5443-20261216}")
R=$(dirname "$(dirname "$(readlink -f "$0")")")
KIT=$R/runs/trial-44d1-20261214
T=$(mktemp -d /tmp/trial5443-go.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
mkdir -p "$T/stubs"
printf '#!/bin/bash\necho "stub bash: $* $(env | grep -E "^(HEAD|FORK|GUARD_GRACE|DEADLINE|IMG|BI_ARGS)=" | sort | tr "\\n" " ")"\n' > "$T/stubs/bash"
chmod +x "$T/stubs/bash"
run() { local n=$1; shift; ( export PATH="$T/stubs:$PATH"; env -u HEAD -u FORK -u GUARD_GRACE -u DEADLINE -u IMG -u BI_ARGS "$@" "$K/$n" ); }   # by its own path: its shebang is the real bash; the stub answers only the exec'd line
for f in trial5443.sh trial5443-go.sh guard5443.sh kept5443.sh probes5443.sh dc5443.sh deadline5443.sh night5443.sh; do bash -n "$K/$f"; check $? "S bash -n $f"; done
G=/root/qwen38fn/runs/nd/trial-44d1-20261214
out=$(run trial5443-go.sh)
check $([ "$out" = "stub bash: $G/trial5443.sh HEAD=29319c7f57 " ] && echo 0 || echo 1) "W1 trial5443-go.sh: the launcher by path, HEAD 29319c7f57"
out=$(run trial5443-go.sh HEAD=1111111111)
check $([ "$out" = "stub bash: $G/trial5443.sh HEAD=29319c7f57 " ] && echo 0 || echo 1) "W2 a HEAD given from outside is not kept: the tree is the trial's"
out=$(run guard5443.sh)
check $([ "$out" = "stub bash: $G/guard44.sh GUARD_GRACE=1800 " ] && echo 0 || echo 1) "W3 guard5443.sh: the kit's guard44.sh by path, grace 1800"
out=$(run guard5443.sh GUARD_GRACE=1800)
check $([ "$out" = "stub bash: $G/guard44.sh GUARD_GRACE=1800 " ] && echo 0 || echo 1) "W4 a grace given from outside is kept"
out=$(run kept5443.sh IMG=vllm-jump-test:f8d35134)
check $([ "$out" = "stub bash: $G/kept44.sh IMG=vllm-jump-test:5443de9e " ] && echo 0 || echo 1) "W5 kept5443.sh: the kit's kept44.sh by path, the candidate's image whatever was given"
out=$(run probes5443.sh IMG=vllm-jump-test:44d15cc4 BI_ARGS=cand-44d1)
check $([ "$out" = "stub bash: $G/probes44.sh BI_ARGS=cand-5443 IMG=vllm-jump-test:5443de9e " ] && echo 0 || echo 1) "W6 probes5443.sh: the kit's probes44.sh by path, the candidate's image and tag"
out=$(run deadline5443.sh)
want="stub bash: $G/deadline44.sh DEADLINE=$(TZ=Europe/Moscow date -d '2026-12-17 03:20:00' +%s) "
check $([ "$out" = "$want" ] && echo 0 || echo 1) "W7 deadline5443.sh: the kit's deadline44.sh by path, the deadline at 03:20 MSK of 2026-12-17"
out=$(run deadline5443.sh DEADLINE=1234567890)
check $([ "$out" = "stub bash: $G/deadline44.sh DEADLINE=1234567890 " ] && echo 0 || echo 1) "W8 a deadline given from outside is kept"
lastline() { tail -n 1 "$K/$1"; }
lastline trial5443-go.sh | /usr/bin/grep -qE '^HEAD=29319c7f57 exec bash "\$D/trial5443\.sh"$'; check $? "S trial5443-go.sh: its last line execs the launcher by path, HEAD set, no argument"
lastline guard5443.sh | /usr/bin/grep -qE "^GUARD_GRACE=\\$\{GUARD_GRACE:-1800\} exec bash $G/guard44\.sh\$"; check $? "S guard5443.sh: its last line execs the kit's guard44.sh by path"
lastline kept5443.sh | /usr/bin/grep -qE "^IMG=vllm-jump-test:5443de9e exec bash $G/kept44\.sh\$"; check $? "S kept5443.sh: its last line execs the kit's kept44.sh by path"
lastline probes5443.sh | /usr/bin/grep -qE "^IMG=vllm-jump-test:5443de9e BI_ARGS=cand-5443 exec bash $G/probes44\.sh\$"; check $? "S probes5443.sh: its last line execs the kit's probes44.sh by path"
lastline deadline5443.sh | /usr/bin/grep -qE "^DEADLINE=\\$\{DEADLINE:-\\$\(.+\\)\} exec bash $G/deadline44\.sh\$"; check $? "S deadline5443.sh: its last line execs the kit's deadline44.sh by path"
for pair in guard44.sh:guard44.sh kept44.sh:kept44.sh probes44.sh:probes44.sh deadline44.sh:deadline44.sh pre44.sh:pre44.sh postwait44.sh:postwait44.sh; do
  n=${pair%%:*}; p=${pair#*:}
  [ -f "$KIT/$p" ]; check $? "S $n is the repository's copy runs/trial-44d1-20261214/$p"
done
# the launcher: the kit's trial44.sh with its header replaced and four lines changed
python3 -I - "$KIT/trial44.sh" "$K/trial5443.sh" <<'PY'
import sys
from pathlib import Path
src, new = Path(sys.argv[1]).read_text(), Path(sys.argv[2]).read_text()
body = src[src.index("RUN=/root/qwen38fn\n"):]
for old, rep in (("FORK=${FORK:-/root/src/vllm-jump/watch-20261214-fork}", "FORK=${FORK:-/root/src/vllm-jump/watch-20261215-fork}"),
                 ("STOCK=${STOCK:-/root/src/vllm-jump/watch-20261214-stock}", "STOCK=${STOCK:-/root/src/vllm-jump/watch-20261215-stock}"),
                 ("NEW_BASE=44d15cc43dd72c1ef9eca8e37ff08704897eb7b8", "NEW_BASE=5443de9e975463966b139b7d0432f074b3f0cfc2"),
                 ("NEW_IMAGE=vllm-jump-test:44d15cc4", "NEW_IMAGE=vllm-jump-test:5443de9e")):
    assert body.count(old) == 1, old
    body = body.replace(old, rep)
head = new[:new.index("RUN=/root/qwen38fn\n")]
same = new == head + body and head.startswith("#!/bin/bash\n# trial5443.sh") and "NEW_BASE=5443de9e" in body
print("SAME" if same else "DIFFERENT")
sys.exit(0 if same else 1)
PY
check $? "S the launcher is made again from the kit's trial44.sh: same to the byte"
echo "trial5443-go-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
