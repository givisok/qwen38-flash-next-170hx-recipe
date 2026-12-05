#!/usr/bin/env python3
"""pname-series.py <stack-tag> <n_salts> - the target's next-token distribution at
the first decision point of the hermes-style call (after `<tool_call>\\n{`, where
'name' opens the canonical body and 'get' the name-as-key one), recomputed cold
n times under different cache salts. Is p('name') a property of the boot, or
does every cold prefill of the same token ids give its own?"""
import hashlib, json, math, os, sys, time, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
TAG, N = sys.argv[1], int(sys.argv[2])


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


ids = json.load(open(f"/root/qwen38fn/runs/jump-next/hermes-prompt-{TAG}.json"))["ids"]
pre = post("/tokenize", {"model": "qwen3.8", "prompt": "<tool_call>\n{\"", "add_special_tokens": False})["tokens"]
pids = ids + pre
sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
print(f"prompt: {len(ids)} tokens, sha of ids {sha}; +{len(pre)} tokens of the prefix")
print(f"prefix {pre!r}")


def one(salt):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": pids, "max_tokens": 1, "temperature": 0,
                                 "logprobs": 20, "cache_salt": salt})
    lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
    top = sorted(lp.items(), key=lambda kv: -kv[1])
    sig = hashlib.sha1(json.dumps([(k, round(v, 4)) for k, v in top[:12]]).encode()).hexdigest()[:8]
    return math.exp(lp.get("name", -99)), math.exp(lp.get("get", -99)), top, sig


rows = []
for i in range(N):
    pn, pg, top, sig = one(f"pname-{TAG}-{i}-{time.time_ns()}")
    rows.append((pn, pg, sig))
    print(f"  salt {i:2d}: p(name)={pn:.3f} p(get)={pg:.3f} top: " + "  ".join(f"{k!r}:{math.exp(v):.3f}" for k, v in top[:4]) + f"  sig={sig}")

pn = sorted(r[0] for r in rows)
pg = sorted(r[1] for r in rows)
print(f"== {N} cold recomputations: p(name) min {pn[0]:.3f} median {pn[N // 2]:.3f} max {pn[-1]:.3f}; "
      f"p(get) min {pg[0]:.3f} median {pg[N // 2]:.3f} max {pg[-1]:.3f}; "
      f"distinct top-12 vectors {len({r[2] for r in rows})}/{N}")

# Repeats: one salt R times against R fresh salts, interleaved. A repeated salt
# finds the prompt in the prefix cache (464 of 465 tokens here: the match unit
# of the fork is 16 tokens, not the block), so only its last token is computed
# again - the single-row path against the full prefill.
R = 10
print(f"== repeats: {R} x the same salt and {R} x a fresh salt, interleaved")
vec = {}
for i in range(R):
    a, b = one("pname-fixed-1"), one(f"pname-fresh-{TAG}-{i}-{time.time_ns()}")
    for x in (a, b):
        vec.setdefault(x[3], []).append(round(x[0], 3))
    print(f"  pair {i:2d}: fixed salt p(name)={a[0]:.3f} p(get)={a[1]:.3f}   fresh salt p(name)={b[0]:.3f} p(get)={b[1]:.3f}")
print(f"== distinct top-12 vectors over the {2 * R} repeats: {len(vec)}; p(name) per vector: " + "; ".join(f"{k}: {v}" for k, v in vec.items()))
