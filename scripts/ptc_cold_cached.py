#!/usr/bin/env python3
"""ptc_cold_cached.py [--big] - the engine's two paths for one prompt with
the SAME token ids: CACHED - the request as it is (the engine finds the
prompt's blocks after the first); COLD - the same request with another
`cache_salt` every time (nothing is reused: the whole prompt is prefilled).
For the reference prompts of live-ref.json, at temperature 0 with the top-5
logprobs of every generated position:
  the first token's top-5 logprobs: the cached path twice (alike?), the cold
    path three times with other salts (alike among themselves?), cold against
    cached (how far apart?);
  a 48-token greedy reply: does it stay word for word the same cold and
    cached, and the largest logprob difference over its positions.
Why: the live gate's first through-the-model check failed on a cold against
a cached comparison (2026-12-06), and the parser check's sampled request
fails three to four times as often on a cold prompt
(tools_auto_cold_cached.py). Lines start with CC |. --big adds the
million-token prompt (its cold runs take a minute each).
"""
import json
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

REF = "/root/qwen38fn/runs/nd/ptc-gate/live-ref.json"
BIG = "--big" in sys.argv
N_TOK = 48


def say(s):
    print(f"CC | {s}", flush=True)


def post(path, body, timeout=1800):
    import urllib.error
    import urllib.request

    req = urllib.request.Request(ab_batt.BASE + path, data=json.dumps(body).encode("utf-8"), headers=ab_batt.hdr())
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")), time.time() - t0, None
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, f"HTTP {e.code}: {e.read()[:300]!r}"


def run(ids, salt=None, max_tokens=N_TOK):
    body = {"model": ab_batt.MODEL, "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "logprobs": 5}
    if salt:
        body["cache_salt"] = salt
    d, dt, err = post("/v1/completions", body)
    if err:
        say(f"   FAIL /v1/completions: {err}")
        return None
    ch = d["choices"][0]
    tops = [dict(t) for t in ch["logprobs"]["top_logprobs"]]
    return {"text": ch["text"], "tops": tops, "tokens": ch["logprobs"]["tokens"], "s": dt,
            "cached": (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)}


def gap(a, b):
    """(the same tokens and top-5 sets all along, the largest logprob difference, the first position that differs, how many positions differ)."""
    n = min(len(a["tops"]), len(b["tops"]))
    worst, first, how = 0.0, None, 0
    same = a["tokens"][:n] == b["tokens"][:n]
    for i in range(n):
        ta, tb = a["tops"][i], b["tops"][i]
        if ta.keys() != tb.keys():
            same = False
            how += 1
            first = i if first is None else first
            continue
        d = max(abs(ta[k] - tb[k]) for k in ta)
        if d:
            how += 1
            first = i if first is None else first
        worst = max(worst, d)
    return same, worst, first, how


def show(label, a, b):
    same, worst, first, how = gap(a, b)
    n = min(len(a["tops"]), len(b["tops"]))
    detail = "logprobs identical" if not how else f"the largest logprob difference {worst:.4f}; {how} of {n} positions differ, the first at {first}"
    say(f"   {label}: {'the same tokens and top-5 all along' if same else 'NOT the same'}; {detail}")
    return same, worst


ref = json.load(open(REF, encoding="utf-8"))
summary = []
for name, r in ref.items():
    if name == "1M" and not BIG:
        continue
    ids = r["ids"]
    c1, c2 = run(ids), run(ids)
    colds = [run(ids, f"cc-{time.time_ns()}") for _ in range(3 if name != "1M" else 1)]
    if c1 is None or c2 is None or any(c is None for c in colds):
        continue
    say(f"{name}: {len(ids)} tokens; cached {c1['cached']} of the prompt in {c1['s']:.1f} s; cold (salted) cached {colds[0]['cached']} in {colds[0]['s']:.1f} s")
    run(ids, max_tokens=1)
    a = run(ids, max_tokens=1)
    b = run(ids, f"cc1-{time.time_ns()}", max_tokens=1)
    if a and b:
        la, lb = a["tops"][0], b["tops"][0]
        d = max(abs(la[k] - lb[k]) for k in la.keys() & lb.keys())
        say(f"   the first token's top-5, cold against cached: {'identical' if la == lb else f'differ by up to {d:.4f}'}")
    show("the cached path twice", c1, c2)
    for k, c in enumerate(colds[1:], start=2):
        show(f"the cold path, salt 1 against salt {k}", colds[0], c)
    same, worst = show(f"a {N_TOK}-token greedy reply, cold against cached", colds[0], c1)
    summary.append((name, same, worst))
say(f"over {len(summary)} prompts: the greedy reply the same cold and cached on {sum(1 for _, s, _ in summary if s)}; "
    + ", ".join(f"{n} {'same' if s else 'differs'} ({w:.3f})" for n, s, w in summary))
say("done")
