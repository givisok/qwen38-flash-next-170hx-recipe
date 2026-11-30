#!/usr/bin/env python3
"""Decode determinism on the live server: the same prompt generated three times.

  g1 - cold (cache_salt A): full prefill + decode
  g2 - cold (cache_salt B): the same tokens, computed again
  g3 - no salt: the seed is served from the prefix cache, decode starts from
       the stored prompt-tail state
  g4 - no salt again: identical to g3, cached start state included

For g1-vs-g2 (prefill + decode), g1-vs-g3 (decode from a stored state) and
g3-vs-g4 (the same cached start state, bit for bit) it reports where
the two token sequences first diverge, how many positions differ, and the mean
|logprob difference| over the common prefix. Two deterministic runs give
"identical" and 0.0000.

usage: python3 ssm_determinism.py <tag> [--tokens 1024] [--prompts 6] [--out DIR]
Raw: <out>/<tag>.json (token ids and decode logprobs of the three runs).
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
import ssm_drift as sd  # noqa: E402


def gen(ids, max_tokens, salt):
    body = {
        "model": m.MODEL,
        "prompt": ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    if salt:
        body["cache_salt"] = salt
    t0 = time.time()
    d = m.post("/v1/completions", body, timeout=3600)
    wall = time.time() - t0
    ch = d["choices"][0]
    lp = ch.get("logprobs") or {}
    toks = lp.get("tokens") or []
    tops = lp.get("top_logprobs") or []
    gids, dec = [], []
    for s, top in zip(toks, tops):
        gids.append(sd.tid(s))
        dec.append(sd.lp_of(top.get(s)) if isinstance(top, dict) else math.nan)
    if lp.get("token_ids"):
        gids = list(lp["token_ids"])
    u = d.get("usage") or {}
    return gids, dec, {"wall": wall, "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}


def cmp(a, b, la, lb, title):
    n = min(len(a), len(b))
    first = next((i for i in range(n) if a[i] != b[i]), None)
    common = n if first is None else first
    mad = sd.mean([abs(la[i] - lb[i]) for i in range(common) if not math.isnan(la[i]) and not math.isnan(lb[i])])
    verdict = "identical" if first is None and len(a) == len(b) else f"diverge at step {first}"
    print(
        f"    {title}: {verdict} | common prefix {common} | lengths {len(a)} vs {len(b)} | "
        f"mean|dlogprob| over the common prefix {mad:.5f}"
    )
    return {"first_divergence": first, "common": common, "len_a": len(a), "len_b": len(b), "mad": mad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--out", default=sd.OUT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print(f"== ssm_determinism tag={a.tag} tokens={a.tokens} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    res = []
    try:
        for seed in sd.STD_SEEDS[: a.prompts]:
            name = seed[0]
            ids = m.tokenize_ids(sd.seed_text(*seed))
            g1, l1, i1 = gen(ids, a.tokens, f"det-{name}-{time.time_ns()}")
            g2, l2, i2 = gen(ids, a.tokens, f"det-{name}-{time.time_ns()}b")
            g3, l3, i3 = gen(ids, a.tokens, None)
            g4, l4, i4 = gen(ids, a.tokens, None)
            print(f"  {name}: seed {len(ids)} tok; cached g1={i1['cached']} g2={i2['cached']} g3={i3['cached']}; "
                  f"generated {len(g1)}/{len(g2)}/{len(g3)} tok")
            r12 = cmp(g1, g2, l1, l2, "cold vs cold  (prefill + decode)")
            r13 = cmp(g1, g3, l1, l3, "cold vs warm (decode only)     ")
            r34 = cmp(g3, g4, l3, l4, "warm vs warm (same start state)")
            res.append({"name": name, "cached": [i1["cached"], i2["cached"], i3["cached"], i4["cached"]], "cold_vs_cold": r12,
                        "cold_vs_warm": r13, "warm_vs_warm": r34, "g1": g1, "g2": g2, "g3": g3, "g4": g4, "l1": l1, "l2": l2, "l3": l3, "l4": l4})
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except Exception as e:  # noqa: BLE001
        print(f"ERR {type(e).__name__}: {str(e)[:300]}")
    if res:
        for k, t in (("cold_vs_cold", "prefill + decode"), ("cold_vs_warm", "decode from a stored state"), ("warm_vs_warm", "same cached start state")):
            ident = sum(1 for r in res if r[k]["first_divergence"] is None and r[k]["len_a"] == r[k]["len_b"])
            print(f"== {t}: identical in {ident} of {len(res)} prompts; mean|dlogprob| over common prefixes "
                  f"{sd.mean([r[k]['mad'] for r in res]):.5f}")
    json.dump({"tag": a.tag, "seconds": time.time() - t0, "prompts": res}, open(f"{a.out}/{a.tag}.json", "w"))
    print(f"== wrote {a.out}/{a.tag}.json")


if __name__ == "__main__":
    main()
