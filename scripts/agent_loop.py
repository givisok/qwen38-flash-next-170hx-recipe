"""A realistic tool loop through the API: ask -> tool call -> the client returns the tool's result -> the model
answers with it. Thinking on (the server default) and off; temperature 0. Read-only for the server state."""
import json, os, sys, urllib.request
B = "http://127.0.0.1:8080"; K = os.environ["QWEN38FN_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + K}
def post(body):
    req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite of the project.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "filter": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact string in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
]
STATE = {"fixed": False}
def _read(a):
    if a.get("path") in ("calc.py", "src/calc.py"):
        return ("def div(a, b):\n    return a / b\n" if STATE["fixed"]
                else "def div(a, b):\n    return a // b   # BUG: integer division\n")
    if a.get("path") == "README.md":
        return "Calculator project. Source in src/, tests in tests/ (pytest)."
    return "ERROR: file not found"
def _tests(a):
    if STATE["fixed"]:
        return "15 passed, 0 failed"
    return "3 failed, 12 passed\nFAILED test_div_half: assert div(5, 2) == 2.5  (got 2)\nFAILED test_div_float: assert div(1, 4) == 0.25  (got 0)\nFAILED test_div_neg: assert div(-7, 2) == -3.5  (got -3)"
def _edit(a):
    STATE["fixed"] = STATE["fixed"] or (a.get("path") in ("calc.py", "src/calc.py") and "//" in a.get("old", ""))
    return "ok: 1 replacement in " + a.get("path", "?")
FAKE = {"read_file": _read, "run_tests": _tests, "edit_file": _edit}
CASES = [
    ("en-fix-bug", "You are a coding agent in /workspace. The tests in tests/ fail. Find the bug in src/calc.py using the tools, fix it with edit_file, then tell me in one sentence what was wrong. Use the tools; do not guess file contents.", ["read_file", "edit_file"]),
    ("ru-fix-bug", "Ты — агент в /workspace. Тесты в tests/ падают. Найди баг в src/calc.py инструментами, исправь его через edit_file и скажи одним предложением, в чём был баг. Не выдумывай содержимое файлов.", ["read_file", "edit_file"]),
    ("en-tests-only", "Run the tests in the current project and tell me which assertions failed.", ["run_tests"]),
    ("ru-tests-only", "Запусти тесты проекта и скажи, какие проверки упали.", ["run_tests"]),
]
ok_all = True
for name, ask, expected in CASES:
    for thinking in (True, False):
        msgs = [{"role": "system", "content": "You are a careful coding assistant. Use the provided tools; never invent tool results."},
                {"role": "user", "content": ask}]
        calls_made, final, steps, bad = [], "", 0, []
        STATE["fixed"] = False
        for step in range(10):
            body = {"model": "qwen3.8", "messages": msgs, "tools": TOOLS, "max_tokens": 4000, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": thinking}}
            d = post(body)
            ch = d["choices"][0]; m = ch["message"]; steps += 1
            tcs = m.get("tool_calls") or []
            if not tcs:
                final = (m.get("content") or "").strip()
                if not final:
                    bad.append(f"step {step}: empty answer (finish {ch.get('finish_reason')})")
                break
            msgs.append({"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning") or m.get("reasoning_content") or None,
                         "tool_calls": tcs})
            for tc in tcs:
                fn = tc["function"]
                try:
                    a = json.loads(fn["arguments"] or "{}")
                except Exception:
                    a = {}
                    bad.append(f"step {step}: arguments not JSON: {fn['arguments']!r}")
                calls_made.append((fn["name"], a))
                if fn["name"] not in FAKE:
                    bad.append(f"step {step}: tool not offered: {fn['name']}")
                    result = f"ERROR: no such tool {fn['name']}"
                else:
                    result = FAKE[fn["name"]](a)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{step}", "content": result})
        missing = [e for e in expected if not any(c[0] == e for c in calls_made)]
        if missing:
            bad.append(f"expected tool calls not made: {missing}")
        if not final:
            bad.append("no final answer")
        ok = not bad
        ok_all &= ok
        print(f"[{name}{' thinking' if thinking else ''}] {'PASS' if ok else 'FAIL'} | steps {steps} | calls {[(n, json.dumps(a, ensure_ascii=False)[:70]) for n, a in calls_made]}")
        print(f"      final: {final[:230]!r}")
        for b in bad:
            print(f"      !! {b}")
print("ALL PASS" if ok_all else "SOME FAILED")
