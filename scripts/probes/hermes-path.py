#!/usr/bin/env python3
"""hermes-path.py <stack-tag> - the target's top-12 next-token logprobs along the
first 8 tokens of the greedy continuation of the hermes-style prompt (the
decision points of the call's shape), as the server reports them."""
import json, math, os, sys, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
TAG = sys.argv[1]
d = json.load(open(f"/root/qwen38fn/runs/jump-next/hermes-prompt-{TAG}.json"))
ids = d["ids"]
print(f"prompt: {len(ids)} tokens")


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


for label, body in (("greedy (temperature 0)", {"temperature": 0}),
                    ("sampled, seed 7 (server default temperature)", {"seed": 7})):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": 10, "logprobs": 12, **body})
    ch = d["choices"][0]
    toks = ch["logprobs"]["tokens"]
    print(f"== {label}: {ch['text'][:90]!r}")
    for i, (t, top) in enumerate(zip(toks, ch["logprobs"]["top_logprobs"])):
        items = sorted(top.items(), key=lambda kv: -kv[1])[:6]
        print(f"  pos {i} chose {t!r} (p={math.exp(top[t]):.3f})  top: " + "  ".join(f"{k!r}:{math.exp(v):.3f}" for k, v in items))
