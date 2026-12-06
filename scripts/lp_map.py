#!/usr/bin/env python3
"""lp_map.py <corpus.txt> <repeats> <prompt tokens ...> - is the last prefill
chunk of a lone request reproducible? For each prompt length: the corpus's
first N tokens as ids through /v1/completions with prompt_logprobs, <repeats>
times in a row; the logprobs and top-1 ids of the LAST CHUNK's positions are
compared across the runs. One line per length:
  prompt N, last chunk C: R runs -> k distinct; differing positions (count,
  first..last) in the run that differs most from the first; the last position
  (the one that decides the next token): logprob same/differ, top-1 same/differ.
With a leading "o<offset>+" a prompt length is given as offset+tail (the
tail is still measured from the last whole 6912 boundary of the offset)."""
import json, math, os, sys, urllib.request

H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
BASE = "http://127.0.0.1:8080"
CH = 6912

def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

def top1(e):
    return max(e, key=lambda k: e[k]["logprob"])

text = open(sys.argv[1], encoding="utf-8").read()
R = int(sys.argv[2])
ids = post("/tokenize", {"model": "qwen3.8", "prompt": text}).get("tokens")
print(f"{os.path.basename(sys.argv[1])}: {len(ids)} tokens; {R} runs per length", flush=True)
for spec in sys.argv[3:]:
    off = 0
    if spec.startswith("o"):
        off, spec = spec[1:].split("+")
        off = int(off)
    n = off + int(spec)
    if n > len(ids):
        print(f"  prompt {n}: beyond the corpus")
        continue
    start = (n // CH) * CH if n % CH else n - CH
    runs = []
    for _ in range(R):
        d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids[:n], "max_tokens": 1, "temperature": 0,
                                     "logprobs": 1, "prompt_logprobs": 1})
        pl = d["choices"][0]["prompt_logprobs"]
        lp, t1 = [], []
        for pos in range(start, n):
            e = pl[pos] if pos < len(pl) else None
            if e and str(ids[pos]) in e:
                lp.append(e[str(ids[pos])]["logprob"])
                t1.append(top1(e))
            else:
                lp.append(math.nan)
                t1.append(None)
        runs.append((lp, t1, (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")))
    lp0, t10, _ = runs[0]
    sig = {tuple(r[0]) for r in runs}
    worst, wd = None, []
    for r in runs[1:]:
        d_ = [i for i in range(n - start) if lp0[i] == lp0[i] and r[0][i] == r[0][i] and lp0[i] != r[0][i]]
        if len(d_) > len(wd):
            worst, wd = r, d_
    flips = sum(1 for a, b in zip(t10, worst[1]) if a != b) if worst else 0
    last = n - start - 1
    lastlp = "same" if not worst or lp0[last] == worst[0][last] else "differ"
    lastt = "same" if not worst or t10[last] == worst[1][last] else "DIFFER"
    cached = "/".join(str(r[2]) for r in runs)
    if not wd:
        print(f"  prompt {n:>6} last chunk {n - start:>5} cached {cached}: {len(runs)} runs IDENTICAL", flush=True)
    else:
        dmax = max(abs(lp0[i] - worst[0][i]) for i in wd)
        print(f"  prompt {n:>6} last chunk {n - start:>5} cached {cached}: {len(runs)} runs -> {len(sig)} DISTINCT; "
              f"differ {len(wd)} of {n - start} positions {wd[0]}..{wd[-1]}, top-1 flips {flips}, |d| max {dmax:.2f}; "
              f"last position: logprob {lastlp}, top-1 {lastt}", flush=True)
