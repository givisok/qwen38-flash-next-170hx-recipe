"""Point logprob probes on whichever stack serves (inside the container): where do two stacks' next-token
distributions agree, where not. Each probe = a full prompt; printed = the top-8 candidates for the next token."""
import json, re, sys, urllib.request
MODEL = "/models/qwen38fn-awq-g32"; BASE = "http://127.0.0.1:8000"
key = re.search(r"^api-key:\s*(\S+)", open("/opt/stack.yml", encoding="utf-8").read(), re.M).group(1)
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}},
    {"type": "function", "function": {"name": "search_docs", "description": "Search the product documentation.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
]
HERMES = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>'
XML = '<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</tool_call>'
SYS = "You are an assistant with tools. Use them whenever they answer the question. Format tool calls exactly as in the earlier turn."
Q1 = "What's the weather in Rome right now? I need it in fahrenheit."
Q2 = "Thanks. Now the same for Paris, in celsius."
import random
rng = random.Random(7)
WORDS = "zephyr cobalt larch onyx quokka vellum sprocket thistle".split()
LINE = " ".join(f"{rng.choice(WORDS)}-{rng.randrange(100, 999)}" for _ in range(12))
P = [
  ("chat:history-hermes -> style", [{"role": "system", "content": SYS}, {"role": "user", "content": Q1}, {"role": "assistant", "content": HERMES}, {"role": "user", "content": Q2}], True, "<tool_call>\n"),
  ("chat:history-xml -> style",    [{"role": "system", "content": SYS}, {"role": "user", "content": Q1}, {"role": "assistant", "content": XML}, {"role": "user", "content": Q2}], True, "<tool_call>\n"),
  ("chat:no-history -> style",     [{"role": "system", "content": "You are an assistant with tools. Use them whenever they answer the question."}, {"role": "user", "content": Q2}], True, "<tool_call>\n"),
  ("chat:history-hermes -> first token after <tool_call>", [{"role": "system", "content": SYS}, {"role": "user", "content": Q1}, {"role": "assistant", "content": HERMES}, {"role": "user", "content": Q2}], True, "<tool_call>"),
  ("chat:history-hermes, thinking on -> style", [{"role": "system", "content": SYS}, {"role": "user", "content": Q1}, {"role": "assistant", "content": "<think>\nCall the tool.\n</think>\n\n" + HERMES}, {"role": "user", "content": Q2}], False, "<think>\nCall the tool in the same format as before.\n</think>\n\n<tool_call>\n"),
  ("raw:copy a random line", None, None, f"Here is a line:\n{LINE}\n\nHere is the same line again:\n"),
  ("raw:second item of the random list", None, None, "Memorise these items:\n1. " + LINE + "\n2. " + LINE.replace("zephyr", "umbra", 1) + "\n\nItem 2 is:\n2. "),
  ("raw:hermes example in a document, then <tool_call>", None, None, f"Example of a call:\n{HERMES}\nEnd of example.\n\nAnother call:\n<tool_call>\n"),
  ("raw:russian prose continuation", None, None, "Москва встретила их мелким дождём. Зонтик остался в машине, и они решили"),
  ("raw:python continuation", None, None, "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib("),
]
def render(messages, tools):
    kw = {"enable_thinking": False}
    if messages and "<think>\nCall the tool" in (messages[2]["content"] if len(messages) > 2 else ""):
        kw = {}
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, **kw)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
for name, messages, tools, prefix in P:
    text = render(messages, TOOLS) if messages else ""
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": text + prefix, "max_tokens": 1, "temperature": 0, "logprobs": 8})
    lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
    top = sorted(lp.items(), key=lambda kv: -kv[1])[:8]
    print(f"{name}\n    " + " | ".join(f"{t!r} {v:.2f}" for t, v in top))
