#!/usr/bin/env python3
"""Solo cold-prefill TTFT on demand: one or more draws of the ladder filler or of the
code corpus (optionally from a `skip` offset, i.e. text nobody has read yet).
Same request as scripts/solo_ttft.py. The API key is read from the environment, header only.
usage: ttft_draw.py filler [draws] | ttft_draw.py code [draws] [skip chars]"""
import json
import os
import random
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
CORPUS = "/root/qwen38fn/tools/corpora/corpus-code.txt"


def filler(target_tokens, nonce):
    """The 11-29 ladder's inventory-record filler (ab_batt.py), verbatim logic."""
    para = ("Record {n}: the quarterly inventory of subsystem {m} lists {n} widgets, "
            "{n7} connectors, and {n3} fasteners, stored in aisle {m} bin {n7}. "
            "The auditor signed page {n3} on day {n} of month {m}. Ref {nonce}.")
    est = target_tokens * 4
    out, total, idx = [], 0, 0
    while total < est:
        n = idx % 977 + 3
        m = idx % 41 + 1
        n7 = (idx * 7) % 997 + 5
        n3 = (idx * 3) % 331 + 2
        s0 = para.format(n=n, m=m, n7=n7, n3=n3, nonce=nonce)
        out.append(s0)
        total += len(s0)
        idx += 1
    return " ".join(out)


def ttft(text, salt):
    body = {"model": "qwen3.8", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": text + "\n\nReply with the single word OK."}],
            "max_tokens": 4, "temperature": 0, "top_p": 1,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_salt": salt}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time()
    first = None
    usage = None
    resp = urllib.request.urlopen(req, timeout=600)
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            continue
        p = line[6:]
        if p == "[DONE]":
            break
        try:
            d = json.loads(p)
        except ValueError:
            continue
        if d.get("usage"):
            usage = d["usage"]
        ch = (d.get("choices") or [{}])[0]
        if ((ch.get("delta") or {}).get("content")) and first is None:
            first = time.time()
    resp.close()
    return usage["prompt_tokens"], first - t0


kind = sys.argv[1] if len(sys.argv) > 1 else "filler"
draws = int(sys.argv[2]) if len(sys.argv) > 2 else 1
skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if kind == "filler":
    text = None
else:
    with open(CORPUS, "rb") as f:  # bytes: a skip may land inside a character
        f.seek(skip)
        text = f.read(540_000).decode("utf-8", errors="ignore")
    print(f"code corpus from char {skip}: {len(text)} chars")
for rep in range(draws):
    nonce = f"cold-{time.time_ns()}"
    body = text if kind == "code" else f"[ref {nonce}] " + filler(139242, nonce) + "\n\nSummarize the records above in one sentence."
    n, t = ttft(body, f"ple-{kind}-{rep}-{time.time_ns() // 1000}")
    print(f"{kind}@{skip} draw {rep}: prompt_tokens={n} ttft={t:.2f}s {n / t:.0f} tok/s", flush=True)
    time.sleep(3)
