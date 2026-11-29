"""The hermes-steered prompt on whichever stack serves: raw generations, what the parser leaves of them,
and the logprobs where the model picks the tool name and the city (inside the serving container)."""
import json, os, re, sys, urllib.request
from collections import Counter
from transformers import AutoTokenizer
sys.path.insert(0, "/usr/local/lib/python3.14/dist-packages" if os.path.isdir("/usr/local/lib/python3.14/dist-packages") else "/usr/local/lib/python3.12/dist-packages")
import vllm
from vllm.entrypoints.generate.base.protocol import FunctionDefinition
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.parser.qwen3 import Qwen3Parser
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
hermes = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>'
msgs = [{"role": "system", "content": "You are an assistant with tools. Use them whenever they answer the question. Format tool calls exactly as in the earlier turn."},
        {"role": "user", "content": "What's the weather in Rome right now? I need it in fahrenheit."},
        {"role": "assistant", "content": hermes},
        {"role": "user", "content": "Thanks. Now the same for Paris, in celsius."}]
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
prompt = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False)
print(f"vllm {vllm.__version__}; prompt tokens {len(tok(prompt, add_special_tokens=False)['input_ids'])}")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
texts = Counter()
for _ in range(N):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt, "max_tokens": 200, "n": 1})
    texts[d["choices"][0]["text"]] += 1
TOOLS_P = [ChatCompletionToolsParam(type="function", function=FunctionDefinition(**t["function"])) for t in TOOLS]
from types import SimpleNamespace
REQ = SimpleNamespace(tools=TOOLS_P, tool_choice="auto", include_reasoning=True)
def parse(text):
    return [(tc.function.name, tc.function.arguments) for tc in Qwen3Parser(tokenizer=tok, tools=TOOLS_P, chat_template_kwargs={"enable_thinking": False}).extract_tool_calls(text, REQ).tool_calls if tc.function]
print(f"\n{N} raw generations through this stack's own parser:")
empty = 0
for t, c in texts.most_common():
    calls = parse(t)
    empty += 0 if calls else c
    print(f"  x{c}: {'PARSED ' + str(calls) if calls else 'EMPTY RESPONSE (dropped)'} <- {t[:150]!r}")
print(f"raw: empty {empty}/{N}")
# the same through the API as a client sees it (non-stream, default sampling)
empty_api = paris = 0
M = 12
for _ in range(M):
    d = post("/v1/chat/completions", {"model": "qwen3.8", "messages": msgs, "tools": TOOLS, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}})
    m = d["choices"][0]["message"]; tc = m.get("tool_calls") or []
    if not tc and not (m.get("content") or "").strip():
        empty_api += 1
    paris += any("paris" in (c["function"]["arguments"].lower()) for c in tc)
print(f"api non-stream: empty {empty_api}/{M}; answered for Paris {paris}/{M}")
# where the decision falls: the tool name and the city
for label, prefix in (("tool name", "<tool_call>\n<function="),
                      ("city", "<tool_call>\n<function=get_weather>\n<parameter=city>\n")):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt + prefix, "max_tokens": 1, "temperature": 0, "logprobs": 8})
    lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
    top = sorted(lp.items(), key=lambda kv: -kv[1])[:8]
    print(f"[{label}] " + " | ".join(f"{t!r} {v:.2f}" for t, v in top))
