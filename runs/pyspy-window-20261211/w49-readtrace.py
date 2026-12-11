#!/usr/bin/env python3
"""w49-readtrace.py - read the torch profiler traces of the PP workers (offer
49, 2026-12-11; taken by w49-trace.sh). All ranks' traces share one clock (the
same baseTimeNanoseconds, timestamps in microseconds since it), so the stages
can be laid on one timeline.

  rank <trace.json[.gz]> [FIRST LAST]
        one stage, step by step (its `execute_context_*` regions = the
        scheduler steps it was given): the step's host time, the
        cudaStreamSynchronize inside it, and what it posted right after the
        step on the sampled-token ring: the broadcast receives (a non-last
        rank) or sends (the last rank) by size, with the GPU kernels' start
        and duration. FIRST LAST limit the rows.
  ring <pp0 trace> <pp1 trace> <pp2 trace> [FROM_MS TO_MS]
        the three ranks on one clock: every step, every long wait for the
        hop (gloo:recv), every stream sync, the hop sends and receives, and
        the ring's broadcasts - who waits for whom.
  kernels <trace.json[.gz]>
        the stage's GPU kernels by total time: its own compute against the
        NCCL kernels, the streams, the busy share of the span.
  kinds <trace.json[.gz]>
        the steps by kind (ctx+gen: a cold prompt's chunk beside the decoders,
        or the decoders alone) and their order - whether every step of a storm
        carries a chunk. The server's iteration counter is read beside it.
  pairing <pp0> <pp1> <pp2> [FROM_STEP]
        the ring's broadcasts by launch order on every rank: the sizes the
        ranks give NCCL for the same call (they must agree). The ranks' traces
        begin at different moments. A third argument: -1 = count from each
        rank's first step that carries the prompt's chunk (kinds shows where
        the storm's steps begin); a positive number = look for the offset in
        calls between the traces (the one with the fewest rows that differ)
        and print the rows with it.

A size is typed and counted in elements: L25 = 25 int64 (5 requests x 5
tokens), I10 = 10 int32, L20 = the drafts of 5 requests. Run it with
python3 -I on a copy: a trace is data from another machine.
"""
import collections
import gzip
import json
import os
import re
import sys

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
REGION = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
BLOCK = ("cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize", "cudaMemcpy", "cudaHostAlloc")


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", errors="replace") as f:
        tr = json.load(f)
    info = tr.get("distributedInfo") or {}
    return tr["traceEvents"], (info.get("rank"), info.get("world_size"))


def short(name):
    m = REGION.match(name)
    return f"{m.group(2)}+{m.group(4)}" if m else name


def size(args):
    return f"{str(args.get('dtype'))[:1]}{args.get('In msg nelems')}"


def collect(ev, rank=None):
    d = {"rank": rank}
    d["regions"] = sorted((e for e in ev if e.get("cat") == "user_annotation" and REGION.match(e.get("name", ""))), key=lambda e: e["ts"])
    main = d["regions"][0]["tid"] if d["regions"] else None
    d["syncs"] = sorted((e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver") and e.get("name") in BLOCK and e.get("ph") == "X" and e.get("dur", 0) >= 100), key=lambda e: e["ts"])
    d["gloo"] = sorted((e for e in ev if e.get("cat") == "user_annotation" and e.get("name", "").startswith("gloo:") and e.get("ph") == "X"), key=lambda e: e["ts"])
    d["hop"] = sorted(
        (
            e
            for e in ev
            if e.get("cat") == "user_annotation"
            and e.get("name", "").startswith(("nccl:send", "nccl:recv"))
        ),
        key=lambda e: e["ts"],
    )
    d["bcast"] = sorted((e for e in ev if e.get("cat") == "cpu_op" and e.get("name") == "record_param_comms" and e.get("args", {}).get("Collective name") == "broadcast"), key=lambda e: e["ts"])
    d["bgpu"] = sorted((e for e in ev if e.get("cat") == "kernel" and "Broadcast" in e.get("name", "")), key=lambda e: e["ts"])
    d["gpu"] = sorted((e for e in ev if e.get("cat") in GPU_CATS), key=lambda e: e["ts"])
    return d


def cmd_rank(path, a):
    ev, (rank, world) = load(path)
    d = collect(ev, rank)
    first, last = (int(a[0]), int(a[1])) if len(a) >= 2 else (0, len(d["regions"]))
    # the last rank sends the ring's tokens, the others post receives
    who = "the last rank (sends the ring)" if rank == world - 1 or rank is None and not d["hop"] else "a non-last rank (receives the ring)"
    print(f"== {os.path.basename(path)[:60]}: rank {rank} of {world}, {who}; {len(d['regions'])} steps")
    print("   #   start_ms  step_ms  sync_ms  ctx+gen   after the step: ring calls -> GPU kernel start (ms after the step), dur")
    t0 = d["regions"][0]["ts"]
    for i, r in enumerate(d["regions"]):
        if not first <= i < last:
            continue
        a0, a1 = r["ts"], r["ts"] + r["dur"]
        nxt = d["regions"][i + 1]["ts"] if i + 1 < len(d["regions"]) else a1 + 30000
        syn = sum(x["dur"] for x in d["syncs"] if a0 <= x["ts"] < a1) / 1e3
        calls = [x for x in d["bcast"] if a1 - 2500 <= x["ts"] < nxt]
        ks = [x for x in d["bgpu"] if a1 - 2500 <= x["ts"] < nxt]
        txt = " ".join(size(x["args"]) for x in calls)
        gpu = "; ".join(f"{(x['ts'] - a1) / 1e3:+.1f},{x['dur'] / 1e3:.1f}" for x in ks)
        print(f"   {i:<3d} {(a0 - t0) / 1e3:9.1f} {r['dur'] / 1e3:8.1f} {syn:8.1f}  {short(r['name']):<8s} {txt:<16s} {gpu}")


def cmd_ring(paths, a):
    t0 = min(collect(load(p)[0])["regions"][0]["ts"] for p in paths) - 20000
    rows = []
    for p, nm in zip(paths, ("rank0/stage1", "rank1/stage2", "rank2/stage3")):
        ev, (rank, _) = load(p)
        d = collect(ev, rank)
        for x in d["regions"]:
            rows.append((x["ts"], 0, nm, "STEP", f"{short(x['name'])}  (host {x['dur'] / 1e3:.0f} ms)", x["ts"] + x["dur"]))
        for x in d["syncs"]:
            rows.append((x["ts"], 0, nm, "sync", f"{x['name']} {x['dur'] / 1e3:.0f} ms", x["ts"] + x["dur"]))
        for x in d["gloo"]:
            rows.append((x["ts"], 0, nm, "wait", f"{x['name']} {x['dur'] / 1e3:.0f} ms", x["ts"] + x["dur"]))
        for x in d["hop"]:
            rows.append((x["ts"], 3, nm, "hop", x["name"], None))
        for x in d["bcast"]:
            rows.append((x["ts"], 1, nm, "ring-call", size(x["args"]), None))
        for x in d["bgpu"]:
            rows.append((x["ts"], 2, nm, "ring-GPU", f"dur {x['dur'] / 1e3:.1f} ms", x["ts"] + x["dur"]))
    lo, hi = (float(a[0]), float(a[1])) if len(a) >= 2 else (0.0, 1e18)
    rows.sort()
    print(f"three ranks on one clock, ms from the first step; rows from {lo} to {hi} ms (STEP/wait/sync rows end at ->)")
    for ts, _, nm, kind, txt, end in rows:
        if lo * 1e3 <= ts - t0 <= hi * 1e3:
            print(f"  {(ts - t0) / 1e3:8.1f} {(f'-> {(end - t0) / 1e3:7.1f}' if end else ' ' * 11):11s} {nm}  {kind:<9s} {txt}")


def cmd_kernels(path):
    ev, (rank, world) = load(path)
    d = collect(ev, rank)
    gpu = d["gpu"]
    if not gpu:
        print("no GPU events")
        return
    span = max(e["ts"] + e.get("dur", 0) for e in gpu) - min(e["ts"] for e in gpu)
    iv = sorted((e["ts"], e["ts"] + e.get("dur", 0)) for e in gpu)
    union, cs, ce = 0, iv[0][0], iv[0][1]
    for s, e2 in iv[1:]:
        if s > ce:
            union += ce - cs
            cs, ce = s, e2
        else:
            ce = max(ce, e2)
    union += ce - cs
    streams = collections.Counter(e.get("tid") for e in gpu)
    tot, cnt = collections.Counter(), collections.Counter()
    for e in gpu:
        k = re.sub(r"_[0-9a-f]{6,}", "", e["name"])[:100]
        tot[k] += e.get("dur", 0)
        cnt[k] += 1
    nccl = sum(v for k, v in tot.items() if "nccl" in k.lower())
    print(f"== {os.path.basename(path)[:60]}: GPU span {span / 1e6:.2f} s, busy (union) {union / 1e6:.2f} s = {100 * union / span:.1f} %; "
          f"NCCL kernels {nccl / 1e6:.2f} s of {sum(tot.values()) / 1e6:.2f} s kernel time")
    print("   streams (events): " + ", ".join(f"s{s} x{n}" for s, n in streams.most_common(8)))
    print("   kernels by total time (ms, count, mean us):")
    for k, v in tot.most_common(20):
        print(f"     {v / 1e3:9.2f}  x{cnt[k]:<6d} {v / cnt[k]:8.1f}  {k}")


def cmd_kinds(path):
    ev, (rank, world) = load(path)
    d = collect(ev, rank)
    reg = d["regions"]
    if not reg:
        print("no steps")
        return
    kinds = collections.Counter(short(e["name"]) for e in reg)
    span = (reg[-1]["ts"] + reg[-1]["dur"] - reg[0]["ts"]) / 1e6
    print(f"== {os.path.basename(path)[:60]}: rank {rank} of {world}; {len(reg)} steps in {span:.2f} s")
    print("   by kind: " + ", ".join(f"{k} x{n}" for k, n in kinds.most_common()))
    print("   order (C = a step with the prompt's chunk, d = the decoders alone, then the generated tokens):")
    line = " ".join(("C" if not short(e["name"]).startswith("0+") else "d") + short(e["name"]).split("+")[1] for e in reg)
    for i in range(0, len(line), 110):
        print(f"     {line[i:i + 110]}")
    # the host time of a step by kind: mean and the sync inside it
    by = collections.defaultdict(list)
    for e in reg:
        by[short(e["name"]).startswith("0+")].append(e)
    for dec_only, es in sorted(by.items()):
        syncs = sum(x["dur"] for e in es for x in d["syncs"] if e["ts"] <= x["ts"] < e["ts"] + e["dur"]) / len(es) / 1e3
        gaps = [(b["ts"] - a["ts"]) / 1e3 for a, b in zip(es, es[1:])]
        mean = lambda v: sum(v) / len(v) if v else 0.0
        print(f"   {'decoders alone' if dec_only else 'with the chunk':14s}: {len(es):3d} steps, host {mean([e['dur'] for e in es]) / 1e3:6.1f} ms, "
              f"sync {syncs:5.1f} ms, period {mean(gaps):6.1f} ms")


def cmd_pairing(paths, mode=0):
    """mode 0: the ranks' n-th calls from the start of each trace; mode < 0: from
    each rank's first step with the chunk; mode > 0 ("best"): the offset in
    calls between the ranks' traces is looked for - the one with the fewest
    rows whose sizes differ - and the rows are printed with it."""
    calls = []
    for p in paths:
        d = collect(load(p)[0])
        if mode < 0:
            first = [x for x in d["regions"] if not short(x["name"]).startswith("0+")]
            if first:
                d["bcast"] = [x for x in d["bcast"] if x["ts"] >= first[0]["ts"]]
                d["bgpu"] = [x for x in d["bgpu"] if x["ts"] >= first[0]["ts"]]
        calls.append((d["bcast"], d["bgpu"]))
    n = min(len(c[0]) for c in calls)
    what = "each rank's first step with the chunk" if mode < 0 else "the start of each trace"
    offs = [0, 0, 0]
    if mode > 0:
        # the ranks' traces begin at different moments: rank r's call i + offs[r-1] is rank 0's call i
        for r in (1, 2):
            best = None
            span = 40 * 3
            for o in range(-span, span + 1):
                bad = tot = 0
                for i in range(n):
                    j = i + o
                    if 0 <= j < len(calls[r][0]):
                        tot += 1
                        bad += size(calls[0][0][i]["args"]) != size(calls[r][0][j]["args"])
                if tot and (best is None or bad < best[0]):
                    best = (bad, o, tot)
            offs[r - 1] = best[1]
        what = f"the start of each trace, the offsets that fit best: rank 1 {offs[0]:+d} calls, rank 2 {offs[1]:+d} calls"
    print(f"the ring's broadcasts by launch order from {what} (NCCL pairs the ranks' n-th calls): the sizes must agree on a row")
    bad = 0
    shown = 0
    for i in range(n):
        idx = [i, i + offs[0], i + offs[1]]
        if any(j < 0 or j >= len(calls[k][0]) for k, j in enumerate(idx)):
            continue
        sizes = [size(calls[k][0][j]["args"]) for k, j in enumerate(idx)]
        diff = len(set(sizes)) != 1
        bad += diff
        shown += 1
        t0 = calls[0][0][idx[0]]["ts"]
        g = " | ".join(f"r{k} {sizes[k]:<4s} call {(calls[k][0][j]['ts'] - t0) / 1e3:+8.1f} gpu {(calls[k][1][j]['ts'] - t0) / 1e3:+8.1f}+{calls[k][1][j]['dur'] / 1e3:6.1f}" for k, j in enumerate(idx))
        print(f"   {i:<5d} {g}{'   <- sizes differ' if diff else ''}")
    print(f"{bad} of {shown} calls with sizes that differ across the ranks")


def main():
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("rank", "ring", "kernels", "kinds", "pairing"):
        print(__doc__)
        return 2
    if a[0] == "rank":
        cmd_rank(a[1], a[2:])
    elif a[0] == "ring":
        cmd_ring(a[1:4], a[4:])
    elif a[0] == "kernels":
        cmd_kernels(a[1])
    elif a[0] == "kinds":
        cmd_kinds(a[1])
    else:
        cmd_pairing(a[1:4], int(a[4]) if len(a) >= 5 else 0)   # pairing pp0 pp1 pp2 [-1 | best > 0]
    return 0


if __name__ == "__main__":
    sys.exit(main())
