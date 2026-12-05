#!/usr/bin/env python3
"""endtag-tokens.py <n> - how the model closes a JSON tool-call body in its
own sampled output: `</tool_call>` as one special token, or spelled out
(`</tool`, `_call`, `>`)? The tokens come from /v1/completions with logprobs
on the hermes-style prompt (no parser on that path)."""
import collections, json, os, sys, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
TAG = sys.argv[2] if len(sys.argv) > 2 else "sw-20261205T130058Z"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


d = json.load(open(f"/root/qwen38fn/runs/jump-next/hermes-prompt-{TAG}.json"))
ids = d["ids"]
vocab = post("/tokenize", {"model": "qwen3.8", "prompt": "</tool_call>", "add_special_tokens": False})["tokens"]
print(f"the tokenizer spells </tool_call> as {len(vocab)} token(s): {vocab}")
shapes = collections.Counter()
examples = {}
for i in range(N):
    r = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": 60, "logprobs": 1, "seed": 1000 + i})
    ch = r["choices"][0]
    text = ch["text"]
    toks = ch["logprobs"]["tokens"]
    tail = toks[-4:]
    body = "name-as-key" if '{"get_weather"' in text or text.startswith('<tool_call>\n{"get') else ("canonical" if '"name"' in text else "other")
    closes = [t for t in toks if t.strip() in ("</tool_call>", "</tool", "_call", ">")]
    if "</tool_call>" in toks:
        how = "special token"
    elif "</tool" in toks:
        how = "spelled out"
    else:
        how = "no end tag"
    shapes[(body, how)] += 1
    examples.setdefault((body, how), (tail, ch["finish_reason"]))
for (body, how), n in shapes.most_common():
    print(f"  {n:3d} x {body:<13} closed by {how:<14} tail tokens {examples[(body, how)][0]} finish={examples[(body, how)][1]}")
