#!/bin/bash
# trial64-go-mock-test.sh [the kit directory] - the three wrappers of the
# trial of 2026-12-15 on a stand-in bash: each hands its knob to the script
# of the 12-14 kit by path and execs it with no argument of its own; a knob
# given from outside is kept; the scripts they exec are the repository's
# copies (sha16). On any machine, a second.
# usage: tests/trial64-go-mock-test.sh runs/trial-64-20261215
K=$(readlink -f "${1:-$(dirname "$0")/../runs/trial-64-20261215}")
R=$(dirname "$(dirname "$(readlink -f "$0")")")
T=$(mktemp -d /tmp/trial64-go.XXXXXX)
trap 'rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
mkdir -p "$T/stubs"
printf '#!/bin/bash\necho "stub bash: $* $(env | grep -E "^(HEAD|FORK|GUARD_GRACE|DEADLINE)=" | sort | tr "\\n" " ")"\n' > "$T/stubs/bash"
chmod +x "$T/stubs/bash"
run() { local n=$1; shift; ( export PATH="$T/stubs:$PATH"; env -u HEAD -u FORK -u GUARD_GRACE -u DEADLINE "$@" "$K/$n" ); }   # by its own path: its shebang is the real bash; the stub answers only the exec inside
for f in trial64-go.sh guard64.sh deadline64.sh; do bash -n "$K/$f"; check $? "S bash -n $f"; done
out=$(run trial64-go.sh)
check $([ "$out" = "stub bash: /root/qwen38fn/runs/nd/trial-44d1-20261214/trial44.sh FORK=/root/src/vllm-jump/trial-64 HEAD=8315dd3703 " ] && echo 0 || echo 1) "W1 trial64-go.sh: the kit's trial44.sh by path, HEAD and FORK of the tree, no argument"
out=$(run guard64.sh)
check $([ "$out" = "stub bash: /root/qwen38fn/runs/nd/trial-44d1-20261214/guard44.sh GUARD_GRACE=1800 " ] && echo 0 || echo 1) "W2 guard64.sh: the kit's guard44.sh by path, grace 1800"
out=$(run deadline64.sh)
want="stub bash: /root/qwen38fn/runs/nd/trial-44d1-20261214/deadline44.sh DEADLINE=$(TZ=Europe/Moscow date -d '2026-12-15 08:00:00' +%s) "
check $([ "$out" = "$want" ] && echo 0 || echo 1) "W3 deadline64.sh: the kit's deadline44.sh by path, the deadline at 08:00 MSK of 2026-12-15"
out=$(run guard64.sh GUARD_GRACE=2400)
check $([ "$out" = "stub bash: /root/qwen38fn/runs/nd/trial-44d1-20261214/guard44.sh GUARD_GRACE=2400 " ] && echo 0 || echo 1) "W4 a grace given from outside is kept"
out=$(run deadline64.sh DEADLINE=1234567890)
check $([ "$out" = "stub bash: /root/qwen38fn/runs/nd/trial-44d1-20261214/deadline44.sh DEADLINE=1234567890 " ] && echo 0 || echo 1) "W5 a deadline given from outside is kept"
for pair in trial44.sh:trial-44d1-20261214/trial44.sh guard44.sh:trial-44d1-20261214/guard44.sh deadline44.sh:trial-44d1-20261214/deadline44.sh; do
  n=${pair%%:*}; p=${pair#*:}
  /usr/bin/grep -qE "/root/qwen38fn/runs/nd/trial-44d1-20261214/$n\"?\$|/$n\$" "$K/"*.sh
  check $? "S some wrapper execs $n by its path"
  /usr/bin/grep -qE "trial-44d1-20261214/$n" "$K/"*.sh && [ -f "$R/runs/$p" ]; check $? "S $n is the repository's copy runs/$p"
done
/usr/bin/grep -qE 'exec bash' "$K/trial64-go.sh" && /usr/bin/grep -qE 'exec bash' "$K/guard64.sh" && /usr/bin/grep -qE 'exec bash' "$K/deadline64.sh"; check $? "S every wrapper execs (nothing runs after it)"
echo "trial64-go-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
