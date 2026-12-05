#!/usr/bin/env python3
"""plainask-probe.py <n> - the deep check's plain ask ("What's the weather in
Paris right now? I need it in celsius.", two tools offered, thinking off),
sampled n times through the chat endpoint: which tool the model picks and
whether the call comes back parsed. The deep check asks it once at the
server's default temperature; this gives the rate. Then the target's own
distribution at the tool-name token of that prompt (XML call format)."""
import collections, importlib.util, json, math, os, sys, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
N = int(sys.argv[1])

spec = importlib.util.spec_from_file_location("deepcheck", "/root/qwen38fn/tools/jump-deepcheck.py")
dc = importlib.util.module_from_spec(spec)
sys.modules["deepcheck"] = dc
spec.loader.exec_module(dc)   # definitions only; main() runs under __main__


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


msgs = [{"role": "system", "content": dc.SYS_TOOLS}, {"role": "user", "content": dc.ASK}]
body = dc.nothink({"model": dc.MODEL, "messages": msgs, "tools": dc.TOOLS, "max_tokens": 400})
rows = collections.Counter()
examples = {}
for _ in range(N):
    m = ((post("/v1/chat/completions", body).get("choices") or [{}])[0].get("message") or {})
    calls = m.get("tool_calls") or []
    if not calls:
        key = f"no call (content {len(m.get('content') or '')} chars)"
    else:
        names = [(c.get("function") or c).get("name") for c in calls]
        key = " + ".join(str(x) for x in names) + (f" x{len(calls)}" if len(calls) > 1 else "")
        if len(calls) == 1:
            fn = c = calls[0].get("function") or calls[0]
            try:
                a = json.loads(fn.get("arguments")) if isinstance(fn.get("arguments"), str) else fn.get("arguments")
                key += " / " + ("Paris" if "paris" in str(a.get("city", "")).lower() else f"city={a.get('city')!r}")
            except Exception as e:
                key += f" / args not JSON: {str(fn.get('arguments'))[:60]!r}"
    rows[key] += 1
    examples.setdefault(key, (m.get("content") or "")[:160])
print(f"== plain ask, {N} sampled answers through the chat endpoint (server default temperature)")
for key, n in rows.most_common():
    print(f"  {n:3d} x {key}")
    if not key.startswith("get_weather / Paris"):
        print(f"        content: {examples[key]!r}")

ids = post("/tokenize", {"model": dc.MODEL, "messages": msgs, "tools": dc.TOOLS,
                         "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
for prefix in ("<tool_call>\n<function=", '<tool_call>\n{"name": "'):
    pids = ids + post("/tokenize", {"model": dc.MODEL, "prompt": prefix, "add_special_tokens": False})["tokens"]
    d = post("/v1/completions", {"model": dc.MODEL, "prompt": pids, "max_tokens": 1, "temperature": 0, "logprobs": 20})
    lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
    top = sorted(lp.items(), key=lambda kv: -kv[1])[:8]
    print(f"== {len(ids)}-token prompt + {prefix!r}: " + "  ".join(f"{t!r}:{math.exp(v):.3f}" for t, v in top))
