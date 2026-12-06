#!/usr/bin/env python3
"""tools_auto_rate.py [n=30] - the parser check's tools_auto request (tool_choice
auto, thinking off, and the SERVER'S DEFAULT temperature: a sample, not the
greedy answer) sent n times: how many answer with one get_weather call naming
Paris - the check's criterion - and how many with another tool; then five times
at temperature 0.

Why: runs/jump-next/sw-parser-20261206T132606Z.out (2026-12-06 16:26 MSK, the
usual set on jump/develop a2184930ac) read "auto, non-stream: ... search_docs(
{"query": "Paris weather current"}) -> FAIL" after seven runs of the check
that all answered get_weather. The prompt is a few hundred tokens - under the
prefix tokenization cache's 4,096 characters - so the cache is not in its way.

The request is jump-deepcheck.py's own: TOOLS, SYS_TOOLS, ASK, nothink, post
and tool_ok are loaded from the parser check's own script (tools/).
Lines start with TR |. Exit status 0 always: it measures.
"""
import importlib.util
import json
import sys
from collections import Counter

spec = importlib.util.spec_from_file_location("jd", "/root/qwen38fn/tools/jump-deepcheck.py")
jd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jd)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
msgs = [{"role": "system", "content": jd.SYS_TOOLS}, {"role": "user", "content": jd.ASK}]


def say(s):
    print(f"TR | {s}", flush=True)


def one(temperature):
    body = jd.nothink({"model": jd.MODEL, "messages": msgs, "tools": jd.TOOLS, "max_tokens": 400})
    body["temperature"] = temperature
    st, d = jd.post("/v1/chat/completions", body)
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    ok, _ = jd.tool_ok(m.get("tool_calls"))
    calls = m.get("tool_calls") or []
    fn = (calls[0].get("function") if calls else {}) or {}
    args = fn.get("arguments")
    try:
        a = json.loads(args) if isinstance(args, str) else (args or {})
    except Exception:
        a = {"<not JSON>": str(args)[:60]}
    shape = (fn.get("name") or "-", json.dumps(a, sort_keys=True, ensure_ascii=False)[:90],
             len(calls), len(m.get("content") or "") > 0, ch.get("finish_reason"))
    return st, ok, shape


for label, temperature in (("the server's default temperature", None), ("temperature 0", 0)):
    n = N if temperature is None else 5
    shapes, ok_n, bad = Counter(), 0, 0
    for _ in range(n):
        st, ok, shape = one(temperature)
        ok_n += ok
        bad += st != 200
        shapes[shape] += 1
    say(f"{label}: n {n}: the check's criterion (one get_weather call naming Paris) met {ok_n}/{n}; HTTP != 200: {bad}")
    for shape, k in shapes.most_common():
        say(f"   {k:3d} x {shape[0]}({shape[1]}) | calls {shape[2]} | text beside the call: {'yes' if shape[3] else 'no'} | finish {shape[4]}")
say("done")
