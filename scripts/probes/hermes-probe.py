#!/usr/bin/env python3
"""hermes-probe.py <n_normal> <n_raw> - the deep check's hermes-style tool-call
probe, repeated: n_normal answers through the parser (as the check does) and
n_raw answers with tool_choice=none, so the model's raw text is visible.
The server samples at its default temperature."""
import collections, json, os, sys, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name."},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "search_docs", "description": "Search the product documentation.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"]}}},
]
SYS = "You are an assistant with tools. Use them whenever they answer the question. Format tool calls exactly as in the earlier turn."
HERMES = ('<tool_call>\n{"name": "get_weather", "arguments": '
          '{"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>')
MSGS = [{"role": "system", "content": SYS},
        {"role": "user", "content": "What's the weather in Rome right now? I need it in fahrenheit."},
        {"role": "assistant", "content": HERMES},
        {"role": "user", "content": "Thanks. Now the same for Paris, in celsius."}]


def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def body(extra):
    b = {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS, "max_tokens": 400,
         "chat_template_kwargs": {"enable_thinking": False}}
    b.update(extra)
    return b


n_normal, n_raw = int(sys.argv[1]), int(sys.argv[2])
kinds = collections.Counter()
examples = {}
for i in range(n_normal):
    d = post(body({}))
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    calls = m.get("tool_calls") or []
    content = (m.get("content") or "").strip()
    if calls:
        fn = calls[0].get("function") or calls[0]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args = {}
        key = f"parsed: {fn.get('name')} city={args.get('city')!r} unit={args.get('unit')!r} ncalls={len(calls)} content_len={len(content)}"
    else:
        key = f"NO CALL: finish={ch.get('finish_reason')} content_len={len(content)} content={content[:70]!r}"
    kinds[key] += 1
    examples.setdefault(key, (m.get("reasoning") or m.get("reasoning_content") or "")[:120])
print(f"== through the parser, {n_normal} answers")
for k, n in kinds.most_common():
    print(f"  {n:3d} x {k}" + (f"   [reasoning: {examples[k]!r}]" if examples[k] else ""))

raws = collections.Counter()
for i in range(n_raw):
    d = post(body({"tool_choice": "none"}))
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    raws[((m.get("content") or "").strip(), ch.get("finish_reason"))] += 1
print(f"== raw text (tool_choice=none), {n_raw} answers")
for (text, fin), n in raws.most_common():
    print(f"  {n:3d} x finish={fin} {text[:200]!r}")
