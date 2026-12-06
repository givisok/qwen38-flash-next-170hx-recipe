#!/usr/bin/env python3
# Written for the rig's py-spy recordings of 2026-12-06 (runs/nd/logs/pyspy-*.raw).
"""pyspy_raw_top.py <recording.raw> [N=18] - what a py-spy raw recording
(py-spy record --format raw: one collapsed stack per line, "...;frame count")
holds, for a process of many threads where one does the work (the vLLM API
server; the engine).

Printed: the samples; the threads (grouped by the frame under the root);
the leaf frames; the "work" stacks - every stack whose leaf is not one of the
known idle leaves - with their last frames; the inclusive share of every
function under vllm/ (a flat profile of the fork's own code).
Run it with python3 -I on a copy: a recording is data from another machine.
"""
import collections
import re
import sys

IDLE = re.compile(
    r"^(?:_worker \(concurrent/futures/thread\.py|Thread\._bootstrap|Thread\.run \(threading|"
    r"Condition\.wait \(threading|GarbageCollectorThread\.run|_PollLikeSelector\.select|"
    r"Runner\.run \(asyncio/runners\.py:128\)|wait \(threading|lock\.acquire|sleep \(|"
    r"Event\.wait|Queue\.get|_run_once \(asyncio)"
)


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 18
    tot = 0
    groups = collections.Counter()  # thread frame -> samples
    leaves = collections.Counter()
    work = []  # (count, frames)
    incl = collections.Counter()
    for ln in open(path, encoding="utf-8", errors="replace"):
        stack, _, cnt = ln.rstrip("\n").rpartition(" ")
        try:
            c = int(cnt)
        except ValueError:
            continue
        fr = stack.split(";")
        tot += c
        groups[fr[1] if len(fr) > 1 else fr[0]] += c
        leaves[fr[-1]] += c
        if not IDLE.match(fr[-1]):
            work.append((c, fr))
            seen = set()
            for f in fr:
                m = re.match(r"^([A-Za-z_<>][\w.<>]*).*\((vllm/[^)]+)\)$", f)
                if m:
                    k = m.group(1) + " (" + m.group(2).rsplit(":", 1)[0] + ")"
                    if k not in seen:
                        seen.add(k)
                        incl[k] += c
    wall = max(groups.values(), default=1)  # the busiest thread's samples = the recording's length
    print(f"{path}: {tot} samples in all threads; the busiest thread {wall} samples")
    print("\nthreads (the frame under the root):")
    for k, v in groups.most_common(6):
        print(f"  {v:7d} {100 * v / tot:5.1f}% of all | {100 * v / wall:5.1f}% threads x length  {k[:120]}")
    print("\nleaf frames:")
    for k, v in leaves.most_common(10):
        print(f"  {v:7d} {100 * v / tot:5.1f}% of all | {100 * v / wall:5.1f}% of the busiest thread's time  {k[:140]}")
    wtot = sum(c for c, _ in work)
    print(f"\nwork samples (leaves that are not idle): {wtot} = {100 * wtot / wall:.1f}% of the busiest thread's time; stacks {len(work)}")
    for c, fr in sorted(work, key=lambda x: -x[0])[:n]:
        print(f"  {c:6d} {100 * c / wall:5.1f}%  " + " < ".join(x[:64] for x in fr[-6:][::-1]))
    print("\ninclusive share of the functions under vllm/ (of the busiest thread's time):")
    for k, v in incl.most_common(n):
        print(f"  {v:6d} {100 * v / wall:5.1f}%  {k[:150]}")


main()
