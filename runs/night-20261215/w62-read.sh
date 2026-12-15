#!/bin/bash
# w62-read.sh - the readings of the two windows of the night of 2026-12-15
# from the files they left in /root/qwen38fn/runs/jump/deep: the sha256 of
# every file, byte comparisons against production's (the baseline arm of
# 12-14, nextbase-20261214T153021Z) and the 12-14 candidate's, the bands
# against production, and where a file that differs starts to differ.
# Runs in CT 101; reads files only.
set -u
cd /root/qwen38fn/runs/jump/deep || exit 1
B=nextbase-20261214T153021Z-lp
C=trial-new-20261214T160730Z-lp
echo "== clock $(TZ=Europe/Moscow date '+%F %T') MSK"
echo "== sha256 (first 16) of the files"
sha256sum $B-ru.corpus-ru.bin $B-prose.corpus-prose.bin $B-code1.corpus-code.bin $B-code2.corpus-code.bin \
  $C-ru.corpus-ru.bin $C-prose.corpus-prose.bin $C-code1.corpus-code.bin \
  w62-r1-ru.corpus-ru.bin w62-r1-prose.corpus-prose.bin w62-r1-code1.corpus-code.bin w62-r1-code2.corpus-code.bin \
  w62b-code1.corpus-code.bin w62b-code2.corpus-code.bin w62b-pre1.corpus-code-prefix400k.bin w62b-pre2.corpus-code-prefix400k.bin \
  | awk '{print substr($1, 1, 16), $2}' | column -t
echo "== byte comparisons"
for pair in "window 1 ru:$B-ru.corpus-ru.bin:w62-r1-ru.corpus-ru.bin" "window 1 prose:$B-prose.corpus-prose.bin:w62-r1-prose.corpus-prose.bin" \
            "window 1 code run 1:$B-code1.corpus-code.bin:w62-r1-code1.corpus-code.bin" "window 1 code run 2:$B-code1.corpus-code.bin:w62-r1-code2.corpus-code.bin" \
            "window 2 code run 2:$B-code1.corpus-code.bin:w62b-code1.corpus-code.bin" "window 2 code run 3:$B-code1.corpus-code.bin:w62b-code2.corpus-code.bin" \
            "window 2 prefix run 2:w62b-pre1.corpus-code-prefix400k.bin:w62b-pre2.corpus-code-prefix400k.bin"; do
  IFS=: read -r name a b <<< "$pair"
  cmp -s "$a" "$b" && echo "  $name against $a: IDENTICAL" || echo "  $name against $a: differs"
done
echo "== bands against production (mean d and |d| mean in nat/token, top-1 flips)"
for pair in "window 1 prose:$B-prose.corpus-prose.bin:w62-r1-prose.corpus-prose.bin" "window 1 code run 1:$B-code1.corpus-code.bin:w62-r1-code1.corpus-code.bin" \
            "the 12-14 candidate code:$B-code1.corpus-code.bin:$C-code1.corpus-code.bin"; do
  IFS=: read -r name a b <<< "$pair"
  echo "-- $name"
  python3 -I /root/qwen38fn/tools/deep_logprob.py --compare "$a" "$b" | awk 'NR == 1 || /@/ {printf "   %s\n", $0}' | cut -c1-120
done
echo "== where a differing file starts to differ from production (position 0 has no logprob and is skipped)"
python3 -I - <<'PY'
import array, struct
def load(p):
    b = open(p, "rb").read()
    n = struct.unpack_from("<i", b, 0)[0]
    lp = array.array("f"); lp.frombytes(b[4 + 4 * n:4 + 8 * n])
    t1 = array.array("i"); t1.frombytes(b[4 + 8 * n:4 + 12 * n])
    return n, lp, t1
nb, lpb, tb = load("nextbase-20261214T153021Z-lp-code1.corpus-code.bin")
for name, f in (("window 1 code run 1", "w62-r1-code1.corpus-code.bin"), ("window 1 code run 2", "w62-r1-code2.corpus-code.bin"),
                ("window 2 code run 2", "w62b-code1.corpus-code.bin"), ("window 2 prefix run 1", "w62b-pre1.corpus-code-prefix400k.bin")):
    n, lp, t1 = load(f)
    d = [i for i in range(1, n) if lp[i] != lpb[i]]
    fl = [i for i in range(1, n) if t1[i] != tb[i]]
    tail = n - d[0] if d else 0
    print("  %-24s %7d positions; differs at %7d; first %7s; last %7s; the stretch from the first on is %d positions; top-1 flips %d" % (
        name, n, len(d), d[0] if d else "-", d[-1] if d else "-", tail, len(fl)))
PY
