#!/usr/bin/env python3
"""w46-profile.py - what the PP workers' threads did in a window of the draws of
offer 46 (py-spy record --nonblocking --threads --idle --format raw, 100 Hz),
in ms per engine step:

  profile <draw dir> [ctl|storm] [top] [out.json]   every worker of one draw
  compare <draw dir A> <draw dir B> [ctl|storm] [top]
        the workers of two draws by stage (the order of their pids): the
        inclusive time of every vLLM function and every leaf frame on the main
        thread, side by side, sorted by what moved

A step = drafts / K over the window (every decoding request drafts once per
step). Blocked and host work are split as in scripts/mix_analyze.py: a leaf
that waits (a wait, a lock, a receive, a sleep) or syncs with the GPU
(item, tolist, cpu, synchronize) is blocked; the rest is host work. py-spy sees
Python frames: the time inside a C call belongs to the Python frame that made
it - so a thread sleeping in a C call named only by its Python frame (the
usage-stats thread's time.sleep) is idle just because IDLE names that frame;
the first captures of 2026-12-11 counted it as work. Run it with python3 -I
on a copy: a capture is data from another machine.
"""
import collections
import glob
import json
import os
import re
import sys

WAIT = re.compile(r"(wait|synchronize|Synchronize|poll|select|recv|sleep|acquire|lock|Lock|Event|get_result|result\b)", re.I)
# stage_host_rows: the fork's PLE row reader ends in a full stream sync (the
# frame is named, not the C call) - its samples are a wait for the GPU
SYNC = re.compile(r"(synchronize|item\b|tolist|cpu\b|numpy|to\(|nonzero|copy_|_synchronize|current_stream|record_stream|Event\.|^stage_host_rows$)", re.I)
IDLE = re.compile(
    r"^(?:_worker \(concurrent/futures/thread\.py|Thread\._bootstrap|Thread\.run \(threading|"
    r"Condition\.wait \(threading|GarbageCollectorThread\.run|_PollLikeSelector\.select|"
    r"Runner\.run \(asyncio/runners\.py|wait \(threading|lock\.acquire|sleep \(|"
    r"Event\.wait|Queue\.get|_run_once \(asyncio)|"
    # vLLM's usage-stats thread sleeps 600 s in a loop: py-spy names the Python
    # frame, not the C call, so the frame reads as work unless it is named here
    r"_report_continuous_usage"
)
FRAME = re.compile(r"^(?:([\w.]+)\.)?(\w+) \(([^)]*)\)$")


def is_sync(leaf):
    return bool(SYNC.search(leaf))


def blocked(leaf):
    return bool(WAIT.search(leaf)) or is_sync(leaf)


def parse(path):
    per_thread = collections.Counter()
    main = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if not line:
            continue
        try:
            stack, _, cnt = line.rpartition(" ")
            cnt = int(cnt)
        except ValueError:
            continue
        m = re.match(r"^thread \(?(\d+)\)?: (.*)$", stack)
        if not m or ";" not in m.group(2):
            continue
        tname, st = m.group(2).split(";", 1)
        per_thread[tname.strip()] += cnt
        if tname.strip() == "MainThread":
            fr = []
            for part in st.split(";"):
                f = FRAME.match(part.strip())
                fr.append((f.group(2), f.group(3)) if f else (part.strip(), "?"))
            main.append((cnt, fr))
    return per_thread, main


def worker_profile(path, window_s, steps, tag):
    per_thread, main = parse(path)
    name = re.search(r"raw_\w+_(.+)_\d+\.txt$", os.path.basename(path)).group(1)
    pid = os.path.basename(path).rsplit("_", 1)[1][:-4]
    total = sum(c for c, _ in main)
    leaves = collections.Counter()
    incl = collections.Counter()
    work_threads = collections.defaultdict(collections.Counter)
    n_block = n_sync = 0
    for c, fr in main:
        leaf = fr[-1][0] if fr else "?"
        leaves[f"{leaf} ({fr[-1][1] if fr else '?'})"] += c
        if blocked(leaf):
            n_block += c
            if is_sync(leaf):
                n_sync += c
        seen = set()
        for func, loc in fr:
            if loc.startswith("vllm/") or func in ("pp_hop", "propose", "sample", "execute_model", "_sample"):
                k = f"{func} ({loc.rsplit(':', 1)[0]})"
                if k not in seen:
                    seen.add(k)
                    incl[k] += c
    # the work of the other threads: samples whose leaf is neither idle nor a wait
    all_stacks = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            stack, _, cnt = line.rpartition(" ")
            cnt = int(cnt)
        except ValueError:
            continue
        m = re.match(r"^thread \(?(\d+)\)?: (.*)$", stack)
        if not m or ";" not in m.group(2):
            continue
        tname, st = m.group(2).split(";", 1)
        if tname.strip() == "MainThread":
            continue
        leaf = FRAME.match(st.rsplit(";", 1)[-1].strip())
        leaf = leaf.group(2) if leaf else st.rsplit(";", 1)[-1].strip()
        if not IDLE.match(leaf) and not blocked(leaf):   # CPU in hand, not a sleeping thread
            work_threads[tname.strip()][leaf] += cnt
    ms = (lambda c: 10.0 * c / steps) if steps else (lambda c: float("nan"))
    return {
        "name": name, "pid": pid, "tag": tag, "window_s": window_s, "steps": steps,
        "ms_per_step_by_window": (1000.0 * window_s / steps) if steps else None,
        "main_samples": total, "threads": dict(per_thread.most_common(8)),
        "blocked_ms": ms(n_block), "sync_ms": ms(n_sync), "host_ms": ms(total - n_block),
        "seen_ms": ms(total),
        "leaves": {k: ms(v) for k, v in leaves.most_common(60)},
        "incl": {k: ms(v) for k, v in incl.most_common(120)},
        "other_work_ms": {t: ms(sum(c.values())) for t, c in sorted(work_threads.items(), key=lambda kv: -sum(kv[1].values()))[:6]},
        "other_work_leaves": {t: {k: ms(v) for k, v in c.most_common(5)} for t, c in list(sorted(work_threads.items(), key=lambda kv: -sum(kv[1].values())))[:6]},
    }


def steps_of(draw, tag):
    s = json.load(open(os.path.join(draw, "summary.json")))
    m = s["metrics"]
    a, b = (m["c0"], m["c1"]) if tag == "ctl" else (m["s0"], m["s1"])
    w = s["window_ctl_s"] if tag == "ctl" else s["window_storm_s"]
    return (b["spec_decode_num_drafts_total"] - a["spec_decode_num_drafts_total"]) / s["k"], w, s


def profiles(draw, tag):
    steps, w, s = steps_of(draw, tag)
    out = [worker_profile(p, w, steps, tag) for p in sorted(glob.glob(os.path.join(draw, f"raw_{tag}_*.txt")),
                                                          key=lambda p: int(p.rsplit("_", 1)[1][:-4]))]
    return out, s


def show(prof, top):
    print(f"-- {prof['name']} (pid {prof['pid']}): main thread {prof['main_samples']} samples = {prof['seen_ms']:.1f} ms/step seen; "
          f"the window says {prof['ms_per_step_by_window']:.1f} ms/step")
    print(f"   blocked {prof['blocked_ms']:6.1f} ms/step (GPU sync {prof['sync_ms']:5.1f}, comms and other {prof['blocked_ms'] - prof['sync_ms']:6.1f}); "
          f"host work {prof['host_ms']:6.1f} ms/step")
    print("   threads (samples): " + ", ".join(f"{t} {n}" for t, n in list(prof["threads"].items())[:6]))
    if prof["other_work_ms"]:
        print("   work outside the main thread: " + "; ".join(
            f"{t} {v:.1f} [" + ", ".join(f"{k.split(' (')[0]} {x:.1f}" for k, x in prof['other_work_leaves'][t].items() if x >= 0.05) + "]"
            for t, v in prof["other_work_ms"].items() if v >= 0.05))
    print("   top leaves (ms/step):")
    for k, v in list(prof["leaves"].items())[:top]:
        print(f"     {v:7.2f}  {k[:150]}")
    print("   inclusive, vLLM functions (ms/step):")
    for k, v in list(prof["incl"].items())[:top]:
        print(f"     {v:7.2f}  {k[:150]}")


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        return 2
    if a[0] == "profile":
        draw = a[1]
        tag = a[2] if len(a) > 2 and a[2] in ("ctl", "storm") else "ctl"
        rest = [x for x in a[2:] if x not in ("ctl", "storm")]
        top = int(rest[0]) if rest and rest[0].isdigit() else 14
        out = rest[1] if len(rest) > 1 else None
        ps, s = profiles(draw, tag)
        print(f"draw {draw} [{tag}]: K={s['k']}, steps {ps[0]['steps']:.0f} in {ps[0]['window_s']:.2f} s; workers {len(ps)}")
        for p in ps:
            show(p, top)
        if out:
            json.dump({"draw": draw, "tag": tag, "k": s["k"], "window_s": ps[0]["window_s"], "steps": ps[0]["steps"], "workers": ps},
                      open(out, "w"), indent=1)
        return 0
    if a[0] == "compare":
        rest = [x for x in a[3:] if x not in ("ctl", "storm")]
        tag = a[3] if len(a) > 3 and a[3] in ("ctl", "storm") else "ctl"
        top = int(rest[0]) if rest and rest[0].isdigit() else 16
        pa, sa = profiles(a[1], tag)
        pb, sb = profiles(a[2], tag)
        print(f"A = {a[1]}: K={sa['k']}, {pa[0]['steps']:.0f} steps in {pa[0]['window_s']:.2f} s = {pa[0]['ms_per_step_by_window']:.1f} ms/step")
        print(f"B = {a[2]}: K={sb['k']}, {pb[0]['steps']:.0f} steps in {pb[0]['window_s']:.2f} s = {pb[0]['ms_per_step_by_window']:.1f} ms/step")
        for xa, xb in zip(pa, pb):
            print(f"\n== stage by pid order: A {xa['name']} ({xa['pid']}) -> B {xb['name']} ({xb['pid']})")
            print(f"   seen      A {xa['seen_ms']:7.1f}   B {xb['seen_ms']:7.1f}   {xb['seen_ms'] - xa['seen_ms']:+7.1f} ms/step")
            print(f"   blocked   A {xa['blocked_ms']:7.1f}   B {xb['blocked_ms']:7.1f}   {xb['blocked_ms'] - xa['blocked_ms']:+7.1f}"
                  f"   (GPU sync A {xa['sync_ms']:.1f} B {xb['sync_ms']:.1f}; comms/other A {xa['blocked_ms'] - xa['sync_ms']:.1f} B {xb['blocked_ms'] - xb['sync_ms']:.1f})")
            print(f"   host work A {xa['host_ms']:7.1f}   B {xb['host_ms']:7.1f}   {xb['host_ms'] - xa['host_ms']:+7.1f}")
            oa = sum(xa["other_work_ms"].values()); ob = sum(xb["other_work_ms"].values())
            print(f"   work in other threads A {oa:7.1f}   B {ob:7.1f}   {ob - oa:+7.1f}")
            for what in ("incl", "leaves"):
                keys = set(xa[what]) | set(xb[what])
                rows = sorted(((xb[what].get(k, 0.0) - xa[what].get(k, 0.0), k) for k in keys), key=lambda r: -abs(r[0]))
                print(f"   {what} by movement (ms/step): A | B | B-A")
                for d, k in rows[:top]:
                    if abs(d) < 0.02 and max(xa[what].get(k, 0.0), xb[what].get(k, 0.0)) < 0.5:
                        continue
                    print(f"     {xa[what].get(k, 0.0):7.2f} | {xb[what].get(k, 0.0):7.2f} | {d:+7.2f}  {k[:120]}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
