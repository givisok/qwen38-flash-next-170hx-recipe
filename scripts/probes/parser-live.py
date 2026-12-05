#!/usr/bin/env python3
"""parser-live.py <stack-tag> - the live server's verdict on fixed raw tool-call
bodies: structured_outputs.regex forces the model to emit exactly the body, so
the response shows what the serving parser makes of it."""
import json, os, re, sys, urllib.request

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
RAW = {
    "canonical json": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "key = name": '<tool_call>\n{"get_weather": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "bare args": '<tool_call>\n{"city": "Paris", "unit": "celsius"}\n</tool_call>',
    "args only": '<tool_call>\n{"arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "parameters key": '<tool_call>\n{"name": "get_weather", "parameters": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "xml": '<tool_call>\n<function=get_weather>\\n<parameter=city>\\nParis\\n</parameter>\\n<parameter=unit>\\ncelsius\\n</parameter>\\n</function>\\n</tool_call>',
    "unoffered name": '<tool_call>\n{"name": "get_time", "arguments": {"city": "Paris"}}\n</tool_call>',
    "nameless no closing": '<tool_call>\n{"get_weather": {"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>',
    # the spellings one boot's sampled answers took (runs/parser-tool-key-20261205.txt)
    "key with glued >": '<tool_call>\n{"get_weather>": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "nested under key": '<tool_call>\n{"get_weather": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}}\n</tool_call>',
    "glued > + closers": '<tool_call>\n{"get_weather>": {"name": "get_weather", "arguments": {"city": "Rome", "unit": "fahrenheit"}}\n</parameter>\n</function>\n</tool_call>',
}


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:300]}


MSGS = [{"role": "user", "content": "Weather in Paris in celsius, please."}]
for name, raw in RAW.items():
    pat = re.escape(raw)
    body = {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS, "max_tokens": 120, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"regex": pat}}
    st, d = post("/v1/chat/completions", body)
    if st != 200:
        print(f"{name:<22} HTTP {st}: {d.get('error', '')[:160]}")
        continue
    ch = d["choices"][0]
    m = ch.get("message") or {}
    calls = [((c.get("function") or c).get("name"), (c.get("function") or c).get("arguments")) for c in (m.get("tool_calls") or [])]
    print(f"{name:<22} finish={ch.get('finish_reason'):<11} calls={json.dumps(calls)} content={(m.get('content') or '')[:70]!r}")
    # and the same, streamed
    body["stream"] = True
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    calls, content, fin = {}, "", None
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                for c in (json.loads(line[5:]).get("choices") or []):
                    fin = c.get("finish_reason") or fin
                    content += (c.get("delta") or {}).get("content") or ""
                    for tc in (c.get("delta") or {}).get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"n": None, "a": ""})
                        if tc.get("function"):
                            slot["n"] = tc["function"].get("name") or slot["n"]
                            slot["a"] += tc["function"].get("arguments") or ""
    except urllib.error.HTTPError as e:
        print(f"{'':<22} stream: HTTP {e.code}")
        continue
    print(f"{'':<22} stream: finish={fin} calls={json.dumps([(v['n'], v['a']) for v in calls.values()])} content={content[:70]!r}")
