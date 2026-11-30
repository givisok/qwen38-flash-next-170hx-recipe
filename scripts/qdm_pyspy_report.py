#!/usr/bin/env python3
"""Share of a worker's py-spy samples by function (#58449 trial).

  qdm_pyspy_report.py <raw file> [thread name, default MainThread] [rate Hz, default 100]

`py-spy record --threads --idle --format raw` writes one collapsed stack per
line: "thread (tid): Name;Class.frame (file:line);...;leaf (file:line) count".
Prints the thread's samples, the share that holds each draft-path function
anywhere on the stack (the numbers upstream's PR thread reports the same way)
and the milliseconds they stand for, then the top leaves. Frames are matched
by method name, so both "propose" and "NgramMTPSpeculator.propose" count.
Compare the two arms on the same lines.
"""
import collections
import sys

WATCH = [
    "propose",
    "num_draft_steps",
    "_run_multi_step_decode",
    "_multi_step_decode",
    "_run_fused_multi_step_decode",
    "_fused_multi_step_decode",
    "_build_uniform_attn_metadata",
    "build_qsa_metadata_triton",
    "build_attn_metadata",
    "_prepare_ngram_context",
]


def main() -> None:
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else "MainThread"
    rate = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    total = 0
    per = collections.Counter()
    leaves = collections.Counter()
    threads = collections.Counter()
    for line in open(path):
        line = line.rstrip("\n")
        if not line:
            continue
        stack, _, n = line.rpartition(" ")
        try:
            n = int(n)
        except ValueError:
            continue
        frames = stack.split(";")
        threads[frames[0]] += n
        if want not in frames[0]:
            continue
        total += n
        methods = [f.split(" (")[0].split(".")[-1] for f in frames[1:]]
        for w in WATCH:
            if w in methods:
                per[w] += n
        leaves[frames[-1]] += n
    print(f"samples {total}")
    for w in WATCH:
        n = per[w]
        print(
            f"{w}: {n} ({100 * n / max(total, 1):.1f} %, "
            f"{1000 * n / rate:.0f} ms)"
        )
    print("top leaves:")
    for f, n in leaves.most_common(10):
        print(f"  {100 * n / max(total, 1):5.1f} % {f[:120]}")
    print("threads: " + ", ".join(f"{t}={n}" for t, n in threads.most_common(8)))


if __name__ == "__main__":
    main()
