#!/usr/bin/env python3
"""retention-branch.py [cut ...] - where a request that branches off a cached
long prompt resumes on the live server: usage.prompt_tokens_details.cached_tokens
per request. One plain 40000-token fill, then branches that diverge at the
given token cuts (default 19008, 17280, 34560, 25920, 20000 on a 1728 block:
11 blocks, one retention interval of 17280, two intervals, 1.5 intervals, a
mid-block cut). Every tail starts with its own word, so the common prefix of
any two requests is exactly the cut. The branch comes first after the fill, so
a hit can only come from a retained checkpoint inside the fill, not from an
earlier branch's replay boundary. A branch that diverges exactly on a
checkpoint cannot use it (the block's hash covers the tokens after it)."""
import json, os, random, sys, urllib.error, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json",
     "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
CUTS = [int(c) for c in sys.argv[1:]] or [19008, 17280, 34560, 25920, 20000]
FILL = 40000
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:300]}


def toks(text):
    st, d = post("/tokenize", {"model": "qwen3.8", "prompt": text})
    return d.get("tokens") or d.get("input_ids")


def run(name, prompt_ids, max_tokens=1):
    st, d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt_ids,
                                     "max_tokens": max_tokens, "temperature": 0})
    u = d.get("usage", {}) if st == 200 else {}
    det = (u.get("prompt_tokens_details") or {})
    err = "" if st == 200 else " " + str(d.get("error", ""))[:120]
    print(f"{name:<44} HTTP {st} prompt_tokens={u.get('prompt_tokens')} "
          f"cached={det.get('cached_tokens')}{err}")


nonce = "%010x" % random.getrandbits(40)
unit = (f"Ledger {nonce} row. Sphinx of black quartz judge my vow and copy the "
        "figure from the left column into the right one. ")
ids = toks(unit * 10000)[:FILL]
print(f"## fill {len(ids)} tokens, cuts {CUTS}, nonce {nonce}")
run(f"fill: {len(ids)}", ids)
for cut in CUTS:
    w = WORDS.pop() if WORDS else "tail"
    run(f"branch: [:{cut}] + '{w} ...'", ids[:cut] + toks(f" {w} {nonce} concludes here."))
run("fill again (control)", ids)
