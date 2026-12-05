#!/usr/bin/env python3
"""trailing-text.py - does the live endpoint keep text written after a tool
call and between two calls? Non-stream against stream. Upstream #72084:
ParserEngine._single_pass_parse drops what _events_to_delta deferred after a
tool event (there is no next delta to flush it into). structured_outputs.regex
forces the exact text, so the response shows what the serving parser makes of
it. Exit status 1 when an answer lost text."""
import json, os, re, sys, urllib.error, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json",
     "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name."},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city", "unit"]}}}]
CALL = ('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", '
        '"unit": "celsius"}}\n</tool_call>')
XML = ('<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n'
       '<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>')
CASES = {
    "json: text before only": "Checking. " + CALL,
    "json: text after only": CALL + "Done.",
    "json: before + after": "Checking. " + CALL + " Done.",
    "json: before + between + after": "Checking. " + CALL + " And also. " + CALL + " Done.",
    "xml: before + after": "Checking. " + XML + " Done.",
    "xml: before + between + after": "Checking. " + XML + " And also. " + XML + " Done.",
}
MSGS = [{"role": "user", "content": "Weather in Paris in celsius, please."}]


def norm(text):
    return re.sub(r"\s+", " ", text or "").strip()


def post(body):
    """(status, parsed JSON or streamed text) of one chat request."""
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=H)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            if not body.get("stream"):
                return r.status, json.loads(r.read())
            calls, content = {}, ""
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                for c in (json.loads(line[5:]).get("choices") or []):
                    content += (c.get("delta") or {}).get("content") or ""
                    for tc in (c.get("delta") or {}).get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"n": None, "a": ""})
                        if tc.get("function"):
                            slot["n"] = tc["function"].get("name") or slot["n"]
                            slot["a"] += tc["function"].get("arguments") or ""
            return r.status, {"content": content, "calls": list(calls.values())}
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:300]}


bad = 0
for name, raw in CASES.items():
    expect = norm(re.sub(re.escape(CALL) + "|" + re.escape(XML), " ", raw))
    body = {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS, "max_tokens": 260,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"regex": re.escape(raw)}}
    st, d = post(body)
    if st != 200:
        print(f"{name:<32} non-stream: HTTP {st}: {d.get('error', '')[:160]}")
        bad += 1
        continue
    m = d["choices"][0].get("message") or {}
    ns, ns_calls = norm(m.get("content")), len(m.get("tool_calls") or [])
    st, d = post(dict(body, stream=True))
    if st != 200:
        print(f"{name:<32} stream: HTTP {st}: {d.get('error', '')[:160]}")
        bad += 1
        continue
    s = norm(d["content"])
    ok = ns == expect and s == expect
    bad += not ok
    print(f"{name:<32} expected={expect!r}\n{'':<32} non-stream={ns!r} calls={ns_calls} "
          f"| stream={s!r} calls={len(d['calls'])} -> {'ok' if ok else 'DIFFERS'}")
print(f"## {len(CASES) - bad}/{len(CASES)} answers keep the text around the calls, "
      f"non-stream and stream")
sys.exit(1 if bad else 0)
