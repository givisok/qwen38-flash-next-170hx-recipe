"""The state where the tests-only loop (thinking off) answered empty: what does the model generate there?"""
import json, re, urllib.request
from collections import Counter
from transformers import AutoTokenizer
MODEL = "/models/qwen38fn-awq-g32"; BASE = "http://127.0.0.1:8000"
key = re.search(r"^api-key:\s*(\S+)", open("/opt/stack.yml", encoding="utf-8").read(), re.M).group(1)
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite of the project.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "filter": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact string in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
]
RESULT = "3 failed, 12 passed\nFAILED test_div_half: assert div(5, 2) == 2.5  (got 2)\nFAILED test_div_float: assert div(1, 4) == 0.25  (got 0)\nFAILED test_div_neg: assert div(-7, 2) == -3.5  (got -3)"
def state(ask):
    return [{"role": "system", "content": "You are a careful coding assistant. Use the provided tools; never invent tool results."},
            {"role": "user", "content": ask},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "run_tests", "arguments": {"path": "."}}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": RESULT}]
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
for name, ask in (("en", "Run the tests in the current project and tell me which assertions failed."),
                  ("ru", "Запусти тесты проекта и скажи, какие проверки упали.")):
    prompt = tok.apply_chat_template(state(ask), tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    print(f"== {name}: prompt tail {prompt[-330:]!r}")
    for i in range(4):
        d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt, "max_tokens": 300, "temperature": 0, "cache_salt": f"es-{name}-{i}-5d21"})
        print(f"  greedy salt {i}: {d['choices'][0]['text'][:260]!r}")
    c = Counter()
    for _ in range(24):
        d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt, "max_tokens": 300})
        t = d["choices"][0]["text"]
        kind = ("tool call: " + re.search(r"<function=([^>\n]+)", t).group(1)) if "<function=" in t else ("tool call (no function tag)" if "<tool_call>" in t else "text answer")
        c[kind] += 1
    print("  sampled x24:", dict(c))
