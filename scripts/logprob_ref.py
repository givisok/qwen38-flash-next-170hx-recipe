#!/usr/bin/env python3
"""Prompt-logprob reference of a fixed, never-read code prompt, for a cross-boot
bit compare (vLLM completions API, prompt_logprobs=1). Key from the environment, header only.
usage: logprob_ref.py <out json> [skip chars] [chars]"""
import hashlib
import json
import os
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
out_path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 1_600_000
size = int(sys.argv[3]) if len(sys.argv) > 3 else 60_000
with open("/root/qwen38fn/tools/corpora/corpus-code.txt", "rb") as f:
    f.seek(skip)
    text = f.read(size).decode("utf-8", errors="ignore")
body = {"model": "qwen3.8", "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1,
        "cache_salt": f"ref-{time.time_ns() // 1000}"}
req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers=H)
t0 = time.time()
d = json.load(urllib.request.urlopen(req, timeout=600))
lp = d["choices"][0]["prompt_logprobs"]
rows = [None if item is None else {k: v["logprob"] for k, v in item.items()} for item in lp]
with open(out_path, "w") as f:
    json.dump({"skip": skip, "size": size, "usage": d.get("usage"), "prompt_logprobs": rows}, f)
flat = json.dumps(rows, sort_keys=True)
print(f"prompt tokens {d['usage']['prompt_tokens']}, logprobs {len(rows) - 1}, {time.time() - t0:.2f} s, "
      f"sha256 {hashlib.sha256(flat.encode()).hexdigest()[:16]} -> {out_path}")
