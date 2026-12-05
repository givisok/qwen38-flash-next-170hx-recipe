#!/usr/bin/env python3
"""ptrace.py - the tool-call deltas of regex-forced bodies as the server sends
them, piece by piece, with the text delta they come with: where a streamed
call's arguments are cut."""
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
    "key = name, rome": '<tool_call>\n{"get_weather": {"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>',
}
MSGS = [{"role": "user", "content": "Weather in Paris in celsius, please."}]
for name, raw in RAW.items():
    for rep in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
        body = {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS, "max_tokens": 120, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "structured_outputs": {"regex": re.escape(raw)}, "stream": True,
                "stream_options": {"include_usage": True}}
        req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
        print(f"== {name}, run {rep}")
        args, tcall = "", None
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                for c in (json.loads(line[5:]).get("choices") or []):
                    d = c.get("delta") or {}
                    tc = d.get("tool_calls") or []
                    if not tc and not d.get("content") and not c.get("finish_reason"):
                        continue
                    desc = []
                    for t in tc:
                        f = t.get("function") or {}
                        desc.append({"index": t.get("index"), "id": t.get("id"), "type": t.get("type"),
                                     "name": f.get("name"), "arguments": f.get("arguments")})
                        args += f.get("arguments") or ""
                        tcall = f.get("name") or tcall
                    print(f"   text={d.get('content')!r:<8} tool=" + json.dumps(desc) + " lens=" + str([len(x["arguments"] or "") for x in desc]) + f" finish={c.get('finish_reason')}")
        print(f"   -> as a client assembles it: {tcall!r} len={len(args)} {args!r}")
