#!/usr/bin/env python3
"""ptc_model_check.py [reps=2] - the live gate's through-the-model check taken
apart. On its first run (2026-12-06 16:38-16:43 MSK, jump/develop a2184930ac)
four of the five reference prompts gave the same top-5 logprobs for the text
tokenized by the server (a cold prefill) and for the ids made outside (a
cached one); the fifth, prose v2 c1 of 47,876 tokens, differed by 0.127 in one
of them. That check puts a cold prefill against a cached one. This probe
tells the tokenizer from the engine:

  1. the ids: /tokenize of every reference text on the server against the ids
     made outside (live-ref.json), list against list.
  2. both on the engine's cached path: the text once more (a hit of the prefix
     tokenization cache by now) and the ids: the first token and its top-5.
  3. cold against cached, the ids the same by construction: fresh copies
     (another first line) of three prompts, `reps` each - /tokenize of the
     copy (a miss: the server's full tokenization), then the text (a hit of
     the cache; a cold prefill), then the ids, then the text and the ids once
     more (all cached): the cached text against the cached ids is the cache's
     ids through the model on the engine's own path; the cold text against the
     cached ids is the engine's cold against cached, with the ids out of the
     question.
Lines start with MC |. Exit status 0 always: it measures.
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

REF = "/root/qwen38fn/runs/nd/ptc-gate/live-ref.json"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
FRESH = ("prose v2 c1", "prose v0 c0", "tools c0")


def say(s):
    print(f"MC | {s}", flush=True)


def post(path, body, timeout=1800):
    req = urllib.request.Request(ab_batt.BASE + path, data=json.dumps(body).encode("utf-8"), headers=ab_batt.hdr())
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")), time.time() - t0, None
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, f"HTTP {e.code}: {e.read()[:300]!r}"


def cache_counters():
    text = urllib.request.urlopen(urllib.request.Request(ab_batt.BASE + "/metrics", headers=ab_batt.hdr()), timeout=30).read().decode("utf-8", "replace")
    out = {}
    for name in ("hits", "misses", "selfcheck_failures"):
        m = re.search("^vllm:prefix_tokenize_cache_" + name + r"_total(?:\{[^}]*\})? ([0-9.eE+]+)$", text, re.M)
        out[name] = None if m is None else int(float(m.group(1)))
    return out


def went(fn):
    """fn() with what the prefix tokenization cache counted around it: (result, seconds, 'a hit' | 'a miss' | 'nothing')."""
    before = cache_counters()
    out = fn()
    after = cache_counters()
    hit, miss = (after["hits"] or 0) - (before["hits"] or 0), (after["misses"] or 0) - (before["misses"] or 0)
    return out, "a hit" if hit else "a miss" if miss else "nothing of the cache"


def completion(prompt):
    body = {"model": ab_batt.MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 5}
    (d, dt, err), how = went(lambda: post("/v1/completions", body))
    if err:
        say(f"   FAIL /v1/completions: {err}")
        return None, dt, None, how, None
    ch = d["choices"][0]
    return ch["text"], dt, dict(ch["logprobs"]["top_logprobs"][0]), how, d["usage"]["prompt_tokens"]


def compare(a, b):
    """(the same first token and the same top-5 tokens, {token: difference of the logprob})."""
    if a[0] is None or b[0] is None:
        return False, {}
    la, lb = a[2], b[2]
    return a[0] == b[0] and la.keys() == lb.keys(), {k: lb[k] - la[k] for k in la.keys() & lb.keys() if la[k] != lb[k]}


def show(label, a, b):
    same, diffs = compare(a, b)
    say(f"   {label}: {a[1]:.2f} s vs {b[1]:.2f} s | the first token and the top-5 tokens the same: {same} | "
        + ("the logprobs identical" if same and not diffs else "the logprobs differ: " + "; ".join(f"{k!r} {v:+.4f}" for k, v in sorted(diffs.items(), key=lambda kv: -abs(kv[1])))))
    return same and not diffs


def tokenize(text):
    (d, dt, err), how = went(lambda: post("/tokenize", {"model": ab_batt.MODEL, "prompt": text}))
    if err:
        say(f"   FAIL /tokenize: {err}")
        return None, dt, how
    return d["tokens"], dt, how


ref = json.load(open(REF, encoding="utf-8"))
c = cache_counters()
say(f"the cache over the boot before: {c}")

say(f"1. the ids of the {len(ref)} reference texts: /tokenize on the server against the ids made outside")
for name, r in ref.items():
    got, dt, how = tokenize(r["text"])
    if got is None:
        continue
    first = next((i for i, (x, y) in enumerate(zip(got, r["ids"])) if x != y), None)
    say(f"   {name}: {len(got)} vs {len(r['ids'])} tokens; {'equal, list for list' if got == r['ids'] else f'THEY DIFFER (first at {first})'}; {how}, {dt:.2f} s")

say("2. both on the engine's cached path: the text once more against the ids")
for name, r in ref.items():
    a = completion(r["text"])
    b = completion(r["ids"])
    show(f"{name} ({len(r['ids'])} tokens; the text: {a[3]}, the ids: {b[3]})", a, b)

say(f"3. cold against cached, the ids the same by construction: fresh copies of {', '.join(FRESH)}, {REPS} each")
cold_vs_cached = [0, 0]
for k in range(REPS):
    for name in FRESH:
        text = f"Запрос {time.time_ns()}\n\n" + ref[name]["text"]
        ids, dt, how = tokenize(text)
        if ids is None:
            continue
        say(f"   copy {k} of {name}: {len(ids)} tokens; /tokenize was {how} in {dt:.2f} s")
        a = completion(text)  # a hit of the cache; a cold prefill
        b = completion(ids)  # cached
        c = completion(text)  # a hit; cached
        d = completion(ids)  # cached
        show(f"      the ids twice on the cached path", b, d)
        ok = show(f"      the text (a hit of the cache) against the ids, both cached", c, d)
        if not ok:
            say(f"      THE CACHE'S IDS ARE NOT THE FULL ONES through the model (prompt_tokens {c[4]} vs {d[4]})")
        same, diffs = compare(a, b)
        cold_vs_cached[0 if same and not diffs else 1] += 1
        show(f"      cold (the text, {a[1]:.1f} s) against cached (the ids): the engine's own difference", a, b)
say(f"   cold against cached: {cold_vs_cached[0]} identical, {cold_vs_cached[1]} with a difference")
say(f"the cache over the boot after: {cache_counters()}")
say("done")
