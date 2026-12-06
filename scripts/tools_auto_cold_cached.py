#!/usr/bin/env python3
"""tools_auto_cold_cached.py [n=60] - the parser check's tools_auto request
(tool_choice auto, thinking off, the server's default temperature) on the
engine's two paths, n samples each, with the SAME token ids: CACHED - the
same prompt every time, the engine finds its blocks after the first; COLD -
the same prompt with another `cache_salt` every time (the salt changes the
first block's hash: nothing is reused, the whole prompt is prefilled). What
comes back is counted by shape: one get_weather call naming Paris (the
check's criterion), another tool, a text answer. Why: the check failed twice
in a row on 2026-12-06 (16:26 MSK: search_docs; 17:14 MSK: a text answer)
after seven passes, and the two runs may have met different paths - the live
gates' million-token conversations evict the small prompt's blocks.
(A first form of this probe changed the question's text instead of salting
the cache: the model then asked back for a clarification in 6 of 80 - the
text's doing, not the path's.)
Lines start with TC |. Exit status 0 always: it measures.
"""
import importlib.util
import json
import sys
import time
from collections import Counter

spec = importlib.util.spec_from_file_location("jd", "/root/qwen38fn/tools/jump-deepcheck.py")
jd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jd)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def say(s):
    print(f"TC | {s}", flush=True)


def one(cold):
    body = jd.nothink({"model": jd.MODEL, "messages": [{"role": "system", "content": jd.SYS_TOOLS}, {"role": "user", "content": jd.ASK}],
                       "tools": jd.TOOLS, "max_tokens": 400})
    if cold:
        body["cache_salt"] = f"probe-{time.time_ns()}"
    st, d = jd.post("/v1/chat/completions", body)
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    calls = m.get("tool_calls") or []
    fn = (calls[0].get("function") if calls else {}) or {}
    ok, _ = jd.tool_ok(calls)
    cached = ((d.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if not calls:
        shape = "a text answer, no call"
    elif ok:
        shape = "get_weather, one call naming Paris - the check's criterion"
    else:
        shape = f"another shape: {fn.get('name')} x {len(calls)}" if fn.get("name") != "get_weather" else "get_weather with other arguments"
    return st, shape, cached, (m.get("content") or "")[:70]


for label, cold in (("CACHED (the same prompt, no salt)", False), ("COLD (the same prompt, another cache salt each time)", True)):
    shapes, cached_n, texts = Counter(), 0, []
    for _ in range(N):
        st, shape, cached, text = one(cold)
        shapes[shape] += 1
        cached_n += cached > 0
        if text:
            texts.append(text)
    say(f"{label}: n {N}; the engine had the prompt's blocks cached in {cached_n} of {N}")
    for shape, k in shapes.most_common():
        say(f"   {k:3d} x {shape}")
    if texts:
        say("   the texts: " + " | ".join(repr(t[:60]) for t in sorted(set(texts))[:3]))
say("done")
