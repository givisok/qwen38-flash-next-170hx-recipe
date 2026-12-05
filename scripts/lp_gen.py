#!/usr/bin/env python3
"""lp_gen.py <corpus.txt> <prompt tokens> [max_tokens=64] - a greedy
generation after a prompt, twice in a row: the two answers' fingerprints.
The prompt is the corpus's first N tokens as ids. Prompts whose last prefill
chunk is not reproducible (2047..3000 tokens here) - does that reach the
generated tokens or stay in that step's logits?"""
import hashlib, json, os, sys, urllib.request

H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
BASE = "http://127.0.0.1:8080"

def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

text = open(sys.argv[1], encoding="utf-8").read()
n, mt = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 64
ids = post("/tokenize", {"model": "qwen3.8", "prompt": text})["tokens"][:n]
fps = []
for i in range(2):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": mt, "temperature": 0,
                                 "logprobs": 0, "prompt_logprobs": 0})
    c = d["choices"][0]
    fps.append((hashlib.sha1(c["text"].encode()).hexdigest()[:12], c["finish_reason"],
                d["usage"]["completion_tokens"]))
same = fps[0][0] == fps[1][0]
print(f"  prompt {n} tokens (last chunk {n - (n // 6912) * 6912 if n % 6912 else 6912}), {mt} greedy tokens, twice: "
      f"{'SAME answer ' if same else 'DIFFERENT answers '}{fps[0][0]} {fps[1][0]} | finish {fps[0][1]}/{fps[1][1]} "
      f"| tokens {fps[0][2]}/{fps[1][2]}")
