#!/usr/bin/env python3
"""Decode-vs-prefill logprob drift on identical tokens (the #68337/#68338 test).

The recurrent (GDN) state is stored in the cache dtype after every decode step.
If that dtype is narrower than the compute dtype, each stored state is rounded
and the rounding accumulates over a reply. This probe measures it on the live
server, with the deployed stack (MTP + ngram), without touching the model:

  1. generate M tokens greedily from a raw-text seed  -> decode logprobs d_i
     (the logprob the server reports for each emitted token);
  2. re-read exactly those token ids as a prompt under a fresh cache_salt
     -> prefill logprobs p_i for the same positions;
  3. the same re-read with a second salt -> p'_i (prefill vs prefill = noise).

Reports by band of decode step: mean |d - p|, the share of positions where
the prefill computation would have chosen another token (its top-1 differs
from the decoded token), and the same two numbers for p vs p'.

usage: python3 ssm_drift.py <tag> [--set std|long|all] [--tokens 3072]
                            [--long-tokens 12288] [--prompts 6] [--out DIR]
Raw arrays: <out>/<tag>.json (token ids, d, p, p2 per prompt; no key).
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.error

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402

CORPORA = "/root/qwen38fn/tools/corpora"
OUT_DIR = "/root/qwen38fn/runs/ssm-ab"
BAND = 512

# (name, corpus, char offset, approx chars): seeds from three domains
STD_SEEDS = [
    ("code-a", "corpus-code.txt", 40000, 2600),
    ("code-b", "corpus-code.txt", 900000, 2600),
    ("code-c", "corpus-code.txt", 2100000, 2600),
    ("prose-a", "corpus-prose.txt", 6000, 2400),
    ("prose-b", "corpus-prose.txt", 96000, 2400),
    ("ru-a", "corpus-ru.txt", 4000, 2000),
]
LONG_SEEDS = [("long-code", "corpus-code.txt", 1400000, 2600), ("long-prose", "corpus-prose.txt", 48000, 2400)]


def tid(s):
    """token id from a 'token_id:N' key, else -1"""
    if isinstance(s, int):
        return s
    if isinstance(s, str) and s.startswith("token_id:"):
        return int(s[9:])
    try:
        return int(s)
    except ValueError:
        return -1


def seed_text(name, corpus, off, n):
    t = open(os.path.join(CORPORA, corpus), encoding="utf-8").read()
    if off + n > len(t):
        off = max(0, len(t) - n - 1)
    return t[off : off + n]


def lp_of(v):
    """logprob of a logprobs entry value: {"logprob": x} (new) or x (old)"""
    if isinstance(v, dict):
        return v["logprob"] if v.get("logprob") is not None else math.nan
    return float(v) if isinstance(v, (int, float)) else math.nan


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def generate(ids, max_tokens, tag):
    body = {
        "model": m.MODEL,
        "prompt": ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    t0 = time.time()
    d = m.post("/v1/completions", body, timeout=3600)
    wall = time.time() - t0
    ch = d["choices"][0]
    lp = ch.get("logprobs") or {}
    toks = lp.get("tokens") or []
    tops = lp.get("top_logprobs") or []
    gen_ids, dec = [], []
    for s, top in zip(toks, tops):
        i = tid(s)
        gen_ids.append(i)
        dec.append(lp_of(top.get(s)) if isinstance(top, dict) else math.nan)
    if lp.get("token_ids"):
        gen_ids = list(lp["token_ids"])
    u = d.get("usage") or {}
    print(
        f"  [{tag}] seed {u.get('prompt_tokens')} tok, generated {len(gen_ids)} tok in {wall:.1f} s "
        f"({len(gen_ids) / wall:.0f} tok/s wall), finish={ch.get('finish_reason')}, "
        f"cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')}",
        flush=True,
    )
    return gen_ids, dec, {"wall": wall, "finish": ch.get("finish_reason"), "seed_tokens": u.get("prompt_tokens")}


def reread(full_ids, salt, tag):
    body = {
        "model": m.MODEL,
        "prompt": full_ids,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": 1,
        "prompt_logprobs": 1,
        "return_tokens_as_token_ids": True,
        "cache_salt": salt,
    }
    t0 = time.time()
    d = m.post("/v1/completions", body, timeout=3600)
    wall = time.time() - t0
    u = d.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    pl = d["choices"][0].get("prompt_logprobs") or []
    out = []
    for pos, entry in enumerate(pl):
        if not entry:
            out.append((math.nan, -1))
            continue
        act = full_ids[pos] if pos < len(full_ids) else -1
        a = None
        for k, v in entry.items():
            if tid(k) == act:
                a = lp_of(v)
                break
        best = max(entry.items(), key=lambda kv: lp_of(kv[1]))
        out.append((a if a is not None else math.nan, tid(best[0])))
    print(
        f"  [{tag}] re-read {u.get('prompt_tokens')} tok, cached={cached}, "
        f"positions returned {sum(1 for x in out if not math.isnan(x[0]))}/{len(out)} in {wall:.1f} s",
        flush=True,
    )
    return out, cached


def compare(a, b, ids_a, ids_b, lo, label_a, label_b, title):
    """bands over positions lo.. : |a-b|, and top-1 disagreement (a's token vs b's top-1)"""
    print(f"  {title}")
    print("    decode steps      n   mean|d|  signed   |>0.5|   argmax differs")
    rows = []
    hi_max = min(len(a), len(b), len(ids_a), len(ids_b))
    for s in range(lo, hi_max, BAND):
        e = min(s + BAND, hi_max)
        idx = [i for i in range(s, e) if not math.isnan(a[i]) and not math.isnan(b[i])]
        if not idx:
            continue
        dif = [a[i] - b[i] for i in idx]
        mad = mean([abs(x) for x in dif])
        sig = mean(dif)
        big = mean([1.0 if abs(x) > 0.5 else 0.0 for x in dif])
        flip = mean([1.0 if ids_b[i] != ids_a[i] else 0.0 for i in idx])
        rows.append(
            {"start": s - lo, "end": e - lo, "n": len(idx), "mad": mad, "signed": sig, "gt05": big, "flip": flip}
        )
        print(
            f"    {s - lo:6d}-{e - lo:<6d} {len(idx):6d}   {mad:7.4f}  {sig:+7.4f}   {big:5.1%}     {flip:5.1%}"
        )
    return rows


def run_prompt(seed, max_tokens, name):
    print(f"\n== {name}: {seed[1]} @ {seed[2]}", flush=True)
    text = seed_text(*seed)
    ids = m.tokenize_ids(text)
    gen, dec, info = generate(ids, max_tokens, name)
    if len(gen) < 64:
        print("  too short, skipped")
        return None
    full = ids + gen
    p, c1 = reread(full, f"ssm-drift-{name}-{time.time_ns()}", name)
    p2, c2 = reread(full, f"ssm-drift-{name}-{time.time_ns()}b", name)
    P = len(ids)
    pv = [x[0] for x in p]
    pt = [x[1] for x in p]
    p2v = [x[0] for x in p2]
    p2t = [x[1] for x in p2]
    rows = []
    rows += [("decode-prefill", r) for r in compare(dec, pv[P:], gen, pt[P:], 0, "d", "p", "decode (d) against prefill (p), same tokens")]
    rows += [("prefill-prefill", r) for r in compare(pv[P:], p2v[P:], pt[P:], p2t[P:], 0, "p", "p'", "prefill against prefill (two salts) = noise")]
    ok = [i for i in range(len(gen)) if not math.isnan(dec[i]) and not math.isnan(pv[P + i])]
    summ = {
        "mad": mean([abs(dec[i] - pv[P + i]) for i in ok]),
        "flip": mean([1.0 if pt[P + i] != gen[i] else 0.0 for i in ok]),
        "mad_noise": mean([abs(pv[P + i] - p2v[P + i]) for i in ok if not math.isnan(p2v[P + i])]),
        "flip_noise": mean([1.0 if pt[P + i] != p2t[P + i] else 0.0 for i in ok if not math.isnan(p2v[P + i])]),
        "mean_d": mean([dec[i] for i in ok]),
        "mean_p": mean([pv[P + i] for i in ok]),
    }
    print(
        f"  SUMMARY {name}: n={len(ok)} mean|d-p| {summ['mad']:.4f} (noise {summ['mad_noise']:.4f}) | "
        f"argmax differs {summ['flip']:.1%} (noise {summ['flip_noise']:.1%}) | mean logprob d {summ['mean_d']:.4f} p {summ['mean_p']:.4f}"
    )
    return {
        "name": name,
        "seed": list(seed),
        "seed_tokens": P,
        "gen_tokens": len(gen),
        "info": info,
        "cached": [c1, c2],
        "gen_ids": gen,
        "d": dec,
        "p": pv[P:],
        "p_top1": pt[P:],
        "p2": p2v[P:],
        "p2_top1": p2t[P:],
        "bands": rows,
        "summary": summ,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--set", default="std", choices=["std", "long", "all", "smoke"])
    ap.add_argument("--tokens", type=int, default=3072)
    ap.add_argument("--long-tokens", type=int, default=12288)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print(f"== ssm_drift tag={a.tag} set={a.set} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    res = []
    try:
        if a.set in ("std", "all"):
            for s in STD_SEEDS[: a.prompts]:
                res.append(run_prompt(s, a.tokens, s[0]))
        if a.set in ("long", "all"):
            for s in LONG_SEEDS:
                res.append(run_prompt(s, a.long_tokens, s[0]))
        if a.set == "smoke":
            res.append(run_prompt(STD_SEEDS[3], 256, "smoke"))
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except Exception as e:  # noqa: BLE001
        print(f"ERR {type(e).__name__}: {str(e)[:300]}")
    res = [r for r in res if r]
    # pooled bands over all prompts
    print(f"\n== POOLED over {len(res)} prompts ({time.time() - t0:.0f} s)")
    for kind in ("decode-prefill", "prefill-prefill"):
        acc = {}
        for r in res:
            for k, row in r["bands"]:
                if k == kind:
                    acc.setdefault((row["start"], row["end"]), []).append(row)
        print(f"  {kind}:   band        mean|d|   argmax differs   (per-prompt min..max of mean|d|)")
        for (s, e), rows in sorted(acc.items()):
            mads = [x["mad"] for x in rows]
            print(
                f"    {s:6d}-{e:<6d}  {mean(mads):7.4f}      {mean([x['flip'] for x in rows]):5.1%}       "
                f"{min(mads):.4f}..{max(mads):.4f}"
            )
    if res:
        print(
            f"  overall: mean|d-p| {mean([r['summary']['mad'] for r in res]):.4f} "
            f"(noise {mean([r['summary']['mad_noise'] for r in res]):.4f}) | "
            f"argmax differs {mean([r['summary']['flip'] for r in res]):.1%} "
            f"(noise {mean([r['summary']['flip_noise'] for r in res]):.1%})"
        )
    json.dump({"tag": a.tag, "set": a.set, "seconds": time.time() - t0, "prompts": res}, open(f"{a.out}/{a.tag}.json", "w"))
    print(f"== wrote {a.out}/{a.tag}.json")


if __name__ == "__main__":
    main()
