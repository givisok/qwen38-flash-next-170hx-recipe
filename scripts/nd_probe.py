#!/usr/bin/env python3
"""Where does the run-to-run non-reproducibility enter? (HTTP only, no restart)

A cold prefill of the same token ids under different cache_salts should give
the same prompt_logprobs. On this stack it does not (runs/ssm-fp32-ab-20261130
section 4). This probe looks at WHERE the differences appear before anything
is restarted:

  shape   the standard seeds x --salts cold re-reads: positions with any
          difference, the FIRST differing position, top-1 flips, bands
  length  prefixes of one long text (16 tokens up to --max-len) x salts:
          is a short prompt bit-reproducible, where does it stop being one
  batch   one prompt alone against --copies of it in ONE request (= one
          prefill step; the copies differ in their last token only, so the
          logprobs of all earlier positions are the same computation):
          equal rows inside one step?  If rows agree inside a step but not
          from step to step, the source is launch-level (addresses, kernel
          choice, a race across launches), not an atomic inside a kernel.
  hist    the same prompt Q sent alternately after conditioner texts A and B
          of the same length: does Q's result follow the previous request?
  converge  the same prompt 60 times: do the results settle once every
          recycled slot / buffer holds data of an identical request?

usage: python3 nd_probe.py <tag> [--sets shape,length,batch,hist,converge]
                            [--salts 3] [--prompts 6] [--copies 4]
                            [--max-len 6144] [--rounds 4] [--repeats 60]
                            [--bands]
Raw: <out>/<tag>.json (token ids and logprob vectors; no key).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402
import ssm_drift as sd  # noqa: E402

OUT_DIR = "/root/qwen38fn/runs/ssm-ab"
BAND = 256


def post(body, timeout=3600):
    t0 = time.time()
    d = m.post("/v1/completions", body, timeout=timeout)
    return d, time.time() - t0


def solo(ids, salt):
    """prompt_logprobs of one prompt: [(logprob, top1_id)] per position"""
    body = {
        "model": m.MODEL,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": 1,
        "prompt_logprobs": 1,
        "return_tokens_as_token_ids": True,
        "cache_salt": salt,
    }
    d, wall = post(body)
    lp, tp, _ = parse(d["choices"][0], ids)
    return lp, tp, usage(d), wall


def group(prompts, salt):
    """several prompts in ONE request (one scheduling step if they fit)"""
    body = {
        "model": m.MODEL,
        "prompt": prompts,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": 1,
        "prompt_logprobs": 1,
        "return_tokens_as_token_ids": True,
        "cache_salt": salt,
    }
    d, wall = post(body)
    rows, tops = [], []
    for ch, ids in zip(d["choices"], prompts):
        lp, tp, _ = parse(ch, ids)
        rows.append(lp)
        tops.append(tp)
    return rows, tops, usage(d), wall


def parse(ch, ids):
    pl = ch.get("prompt_logprobs") or []
    lp, tp, act = [], [], []
    for pos, entry in enumerate(pl):
        if not entry or pos >= len(ids):
            lp.append(math.nan)
            tp.append(-1)
            act.append(math.nan)
            continue
        want = ids[pos]
        a = None
        for k, v in entry.items():
            if sd.tid(k) == want:
                a = sd.lp_of(v)
                break
        best = max(entry.items(), key=lambda kv: sd.lp_of(kv[1]))
        lp.append(a if a is not None else math.nan)
        tp.append(sd.tid(best[0]))
        act.append(want)
    return lp, tp, act


def usage(d):
    u = d.get("usage") or {}
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def diff(a, b, ta, tb, upto=None):
    """a, b: logprob lists (nan allowed) -> where and how much they differ"""
    n = min(len(a), len(b)) if upto is None else min(len(a), len(b), upto)
    idx = [i for i in range(n) if not math.isnan(a[i]) and not math.isnan(b[i])]
    ds = [(i, a[i] - b[i]) for i in idx if a[i] != b[i]]
    flips = [i for i in idx if ta[i] != tb[i]]
    bands = []
    for s in range(0, n, BAND):
        e = min(s + BAND, n)
        ii = [i for i in idx if s <= i < e]
        if not ii:
            continue
        dd = [abs(a[i] - b[i]) for i in ii]
        bands.append(
            {
                "start": s,
                "end": e,
                "n": len(ii),
                "ndiff": sum(1 for x in dd if x > 0),
                "mad": sd.mean(dd),
                "max": max(dd),
                "flips": sum(1 for i in ii if ta[i] != tb[i]),
            }
        )
    absd = [abs(x) for _, x in ds]
    return {
        "n": len(idx),
        "ndiff": len(ds),
        "first": ds[0][0] if ds else None,
        "mad": sd.mean([abs(a[i] - b[i]) for i in idx]),
        "max": max(absd) if absd else 0.0,
        "flips": len(flips),
        "first_flip": flips[0] if flips else None,
        "bands": bands,
    }


def fmt(r):
    return (
        f"differ {r['ndiff']:5d}/{r['n']} ({r['ndiff'] / max(r['n'], 1):5.1%})  first at {str(r['first']):>5}  "
        f"mean|d| {r['mad']:.5f}  max|d| {r['max']:.4f}  top-1 flips {r['flips']:3d} (first {r['first_flip']})"
    )


def show_bands(r):
    for b in r["bands"]:
        print(
            f"        {b['start']:5d}-{b['end']:<5d} n={b['n']:4d} differ {b['ndiff']:4d}  mean|d| {b['mad']:.5f}  "
            f"max {b['max']:.4f}  flips {b['flips']}"
        )


def sig(lp, upto):
    """short digest of the first `upto` logprobs (to count distinct results)"""
    return hashlib.sha1(json.dumps([round(x, 6) if not math.isnan(x) else None for x in lp[:upto]]).encode()).hexdigest()[:10]


def set_shape(a, res):
    for seed in sd.STD_SEEDS[: a.prompts]:
        name = seed[0]
        ids = m.tokenize_ids(sd.seed_text(*seed))
        runs, info = [], []
        for k in range(a.salts):
            lp, tp, _, wall = solo(ids, f"nd-{name}-{k}-{time.time_ns()}")
            runs.append((lp, tp))
            info.append({"wall": wall})
        print(f"  {name}: {len(ids)} tokens, {a.salts} cold re-reads, distinct results {len({sig(r[0], 10**9) for r in runs})}")
        pairs = []
        for i in range(a.salts):
            for j in range(i + 1, a.salts):
                r = diff(runs[i][0], runs[j][0], runs[i][1], runs[j][1])
                pairs.append(r)
                print(f"      run {i} vs {j}: {fmt(r)}")
                if a.bands:
                    show_bands(r)
        res.append({"name": name, "tokens": len(ids), "pairs": pairs, "lp": [x[0] for x in runs], "top1": [x[1] for x in runs], "info": info})


def set_length(a, res):
    text = sd.seed_text("long-code", "corpus-code.txt", 2100000, 30000)
    ids = m.tokenize_ids(text)
    lens = [x for x in (16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144) if x <= a.max_len and x <= len(ids)]
    for L in lens:
        p = ids[:L]
        runs = [solo(p, f"nd-len-{L}-{k}-{time.time_ns()}") for k in range(a.salts)]
        lps = [x[0] for x in runs]
        tps = [x[1] for x in runs]
        rs = [diff(lps[i], lps[j], tps[i], tps[j]) for i in range(a.salts) for j in range(i + 1, a.salts)]
        distinct = len({sig(x, 10**9) for x in lps})
        print(
            f"    {L:5d} tokens: distinct results {distinct}/{a.salts}; "
            + " | ".join(
                f"{r['ndiff']}/{r['n']} differ, first {r['first']}, max {r['max']:.4f}, flips {r['flips']}" for r in rs
            )
        )
        res.append({"len": L, "distinct": distinct, "pairs": rs, "lp": lps, "top1": tps})


def set_batch(a, res, mixed=False):
    seed = sd.STD_SEEDS[0]
    ids = m.tokenize_ids(sd.seed_text(*seed))
    P = len(ids)
    salt = lambda tag: f"nd-{tag}-{time.time_ns()}"  # noqa: E731
    solo_runs = []
    for k in range(a.salts):
        lp, tp, _, wall = solo(ids, salt("b-solo"))
        solo_runs.append((lp, tp))
        solo_w = wall
    # copies: identical except the last token; positions < P-1 are the same computation
    base = ids[:-1]
    tails = [ids[-1]] + [(ids[-1] + 17 * (k + 1)) % 150000 for k in range(a.copies - 1)]
    copies = [base + [t] for t in tails]
    grp_runs, walls = [], []
    for k in range(a.salts):
        rows, tops, u, wall = group(copies, salt("b-group"))
        grp_runs.append((rows, tops))
        walls.append(wall)
        print(f"    batch of {a.copies} (same first {P - 1} tokens): prompt_tokens {u['prompt_tokens']} cached {u['cached']} wall {wall:.2f} s (solo {solo_w:.2f} s)")
    for k, (rows, tops) in enumerate(grp_runs):
        within = [diff(rows[0], rows[c], tops[0], tops[c], upto=P - 1) for c in range(1, a.copies)]
        vs_solo = diff(rows[0], solo_runs[k][0], tops[0], solo_runs[k][1])
        print(
            f"    batch run {k}: inside one step, copy0 vs others -> "
            + " | ".join(f"{r['ndiff']} differ, max {r['max']:.4f}" for r in within)
        )
        print(f"                   same run, copy0 vs the solo re-read -> {fmt(vs_solo)}")
        # With a canonical token order inside every expert, the copy on rows
        # 0..P-1 is the solo computation bit for bit (its tokens keep their flat
        # indices; the other copies only add higher ones after them). Which copy
        # that is tells whether the scheduler kept the order of the list.
        per_copy = [diff(rows[c], solo_runs[k][0], tops[c], solo_runs[k][1], upto=P - 1)["ndiff"] for c in range(a.copies)]
        print(f"                   every copy vs the solo re-read (first {P - 1} positions), differ -> {per_copy}")
    across = [diff(grp_runs[i][0][0], grp_runs[j][0][0], grp_runs[i][1][0], grp_runs[j][1][0]) for i in range(a.salts) for j in range(i + 1, a.salts)]
    for r in across:
        print(f"    batch run vs batch run (copy0): {fmt(r)}")
    res.append(
        {
            "copies": a.copies,
            "walls": walls,
            "solo_w": solo_w,
            "group": [[list(r) for r in g[0]] for g in grp_runs],
            "group_top1": [[t for t in g[1]] for g in grp_runs],
            "solo": [x[0] for x in solo_runs],
            "solo_top1": [x[1] for x in solo_runs],
        }
    )


def cond_ids(seed, n):
    """the first n tokens of another corpus text (a conditioner of the same length)"""
    ids = m.tokenize_ids(sd.seed_text(*seed))
    return (ids + ids[: n])[:n] if len(ids) < n else ids[:n]


def set_hist(a, res):
    """does the result of Q depend on what ran right before it?"""
    seed = sd.STD_SEEDS[0]
    q = m.tokenize_ids(sd.seed_text(*seed))
    conds = {
        "A": cond_ids(sd.STD_SEEDS[3], len(q)),
        "B": cond_ids(sd.STD_SEEDS[5], len(q)),
    }
    groups = {"Q": [], "A": [], "B": []}  # Q's logprobs keyed by the prompt that ran right before
    prev = "Q"
    for k in range(a.rounds):
        for name, ids in (("Q", q), ("A", conds["A"]), ("Q", q), ("B", conds["B"])):
            lp, tp, _, _ = solo(ids, f"nd-hist-{k}-{name}-{time.time_ns()}")
            if name == "Q":
                groups[prev].append((lp, tp))
            prev = name
    for key in ("Q", "A", "B"):
        g = groups[key]
        print(f"    Q right after {key}: {len(g)} runs, distinct results {len({sig(x[0], 10**9) for x in g})}")
    ga, gb = groups["A"], groups["B"]
    if len(ga) > 1 and len(gb) > 1:
        print("      Q-after-A pairwise: " + " | ".join(f"{diff(ga[0][0], x[0], ga[0][1], x[1])['ndiff']} differ" for x in ga[1:]))
        print("      Q-after-B pairwise: " + " | ".join(f"{diff(gb[0][0], x[0], gb[0][1], x[1])['ndiff']} differ" for x in gb[1:]))
        print(f"      Q-after-A[0] vs Q-after-B[0]: {fmt(diff(ga[0][0], gb[0][0], ga[0][1], gb[0][1]))}")
    res.append(
        {
            "q_tokens": len(q),
            "afterQ": [x[0] for x in groups["Q"]],
            "afterA": [x[0] for x in ga],
            "afterB": [x[0] for x in gb],
            "afterA_top1": [x[1] for x in ga],
            "afterB_top1": [x[1] for x in gb],
        }
    )


def set_converge(a, res):
    """the same prompt many times: do the results settle (history) or keep
    changing (timing)?"""
    seed = sd.STD_SEEDS[0]
    q = m.tokenize_ids(sd.seed_text(*seed))
    n = a.repeats
    lps = []
    for k in range(n):
        lp, _, _, _ = solo(q, f"nd-conv-{k}-{time.time_ns()}")
        lps.append(lp)
    sigs = [sig(x, 10**9) for x in lps]
    half = n // 2
    last_pair = diff(lps[-1], lps[-2], lps[-1], lps[-2])
    print(
        f"    {n} identical prompts: distinct results {len(set(sigs))} "
        f"(first half {len(set(sigs[:half]))}, second half {len(set(sigs[half:]))}); "
        f"last two: {last_pair['ndiff']} differ, max {last_pair['max']:.4f}"
    )
    res.append({"n": n, "sigs": sigs, "lp": lps, "last_pair": last_pair})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sets", default="shape,length,batch")
    ap.add_argument("--salts", type=int, default=3)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=60)
    ap.add_argument("--bands", action="store_true")
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print(f"== nd_probe tag={a.tag} sets={a.sets} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    res = {}
    try:
        if "shape" in a.sets:
            print("\n== shape: standard seeds, cold re-reads under different salts")
            r = []
            set_shape(a, r)
            res["shape"] = r
        if "length" in a.sets:
            print("\n== length: prefixes of one text")
            r = []
            set_length(a, r)
            res["length"] = r
        if "batch" in a.sets:
            print(f"\n== batch: one prompt alone vs {a.copies} near-identical copies in one request")
            r = []
            set_batch(a, r)
            res["batch"] = r
        if "hist" in a.sets:
            print("\n== hist: the same prompt Q after conditioner A and after conditioner B")
            r = []
            set_hist(a, r)
            res["hist"] = r
        if "converge" in a.sets:
            print("\n== converge: the same prompt many times")
            r = []
            set_converge(a, r)
            res["converge"] = r
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}")
    except Exception as e:  # noqa: BLE001
        print(f"ERR {type(e).__name__}: {str(e)[:400]}")
    json.dump({"tag": a.tag, "seconds": time.time() - t0, "sets": a.sets, "args": vars(a), "results": res}, open(f"{a.out}/{a.tag}.json", "w"))
    print(f"== wrote {a.out}/{a.tag}.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
