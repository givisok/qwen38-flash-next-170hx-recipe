#!/usr/bin/env python3
"""lp_tail.py <corpus.txt> <base> <tail ...> - is the last prefill chunk of
a prompt reproducible? The corpus's first <base> tokens (a whole number of
the rig's 6912-token chunks) plus a tail of each given length, as token ids
through /v1/completions with prompt_logprobs, twice in a row; the logprobs
of the tail positions of the two runs are compared. Prints per tail length:
identical, or how many positions differ from which one."""
import array, json, math, os, sys, urllib.request

H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
BASE = "http://127.0.0.1:8080"

def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

text = open(sys.argv[1], encoding="utf-8").read()
nb = int(sys.argv[2])
tails = [int(x) for x in sys.argv[3:]]
ids = post("/tokenize", {"model": "qwen3.8", "prompt": text}).get("tokens")
print(f"{os.path.basename(sys.argv[1])}: {len(ids)} tokens; base {nb} = {nb / 6912:g} chunks of 6912")
for t in tails:
    n = nb + t
    if n > len(ids):
        print(f"  tail {t}: beyond the corpus")
        continue
    runs = []
    for _ in range(2):
        d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids[:n], "max_tokens": 1, "temperature": 0,
                                     "logprobs": 1, "prompt_logprobs": 1})
        pl = d["choices"][0]["prompt_logprobs"]
        lp = []
        for pos in range(nb, n):
            e = pl[pos] if pos < len(pl) else None
            lp.append(e[str(ids[pos])]["logprob"] if e and str(ids[pos]) in e else math.nan)
        runs.append((lp, (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")))
    d_ = [i for i in range(t) if runs[0][0][i] == runs[0][0][i] and runs[1][0][i] == runs[1][0][i]
          and runs[0][0][i] != runs[1][0][i]]
    where = "identical" if not d_ else f"DIFFER {len(d_)} of {t} positions, from tail position {d_[0]} ({d_[-1]})"
    print(f"  tail {t:>5} (prompt {n:>6}, cached {runs[0][1]}/{runs[1][1]}): {where}")
    sys.stdout.flush()
