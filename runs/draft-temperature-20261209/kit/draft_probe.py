#!/usr/bin/env python3
"""draft_probe.py <out.json> [N] [passes] - the server's spec-decode counters
around waves of SAMPLED requests, lane by lane: the share of draft tokens
accepted, tokens per step, ms per step, and the decode speed under that
traffic. The sampling is the agents' (temperature 1.0, top_p 0.95, top_k 20,
the model's own defaults): the acceptance the agent traffic gets. The
temperature-0 battery drafts by argmax and cannot see a change of the draft
sampling.

Lanes (the code tasks of sd_bench, English and Russian prose, questions that
make the model think, agent-style requests with tools declared):
  code        sd_bench's 32 code tasks, thinking off, 400 tokens
  prose-en    8 English essay asks x 2 seeds, thinking off, 400 tokens
  prose-ru    8 Russian essay asks x 2 seeds, thinking off, 400 tokens
  reason      16 questions, thinking on, 512 tokens
  agent       16 coding-agent tasks with tools, thinking on, 768 tokens
  structured  counting 1..200 x 4, thinking off
Every lane starts on an idle server, after a short sampled warm-up wave at
the same concurrency (the first sampled requests of a boot compile kernels);
the counters are read at both ends, and a foreign request shows in their
difference from the lane's own request count and token sum. The per-request
seeds are fixed by lane, index and pass. The key comes from the environment
and is used in the header only.
  --smoke                  2 prompts a lane, 48 tokens: the mechanics only
  --temp T --top-p P --top-k K   another sampling than the agents'
"""
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
sys.path.insert(0, "/root/qwen38fn/tools")
import sd_bench as B  # the code tasks, and the request shape

H = {"Content-Type": "application/json", "Accept": "text/event-stream",
     "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
K = 4  # draft tokens per request per step (MTP-4)
GEN, DRAFTS, ACCEPTED, DONE = ("vllm:generation_tokens_total", "vllm:spec_decode_num_drafts_total",
                               "vllm:spec_decode_num_accepted_tokens_total", "vllm:request_success_total")
# num_drafts counts the draft rounds (one a request and verification step), each of K draft tokens
DTOK = "vllm:spec_decode_num_draft_tokens_total"
POS = "vllm:spec_decode_num_accepted_tokens_per_pos_total"

EN_PROSE = [
    B.PROSE,
    "Write a detailed essay on why the Western Roman Empire fell, covering its economy, politics, army and neighbours.",
    "Explain in detail how vaccines train the immune system, from the first dose to long-lived memory cells.",
    "Describe the water cycle step by step, from evaporation over the ocean to rain over land and rivers back to the sea.",
    "Write a thorough explanation of how compound interest works, with examples of savings, loans and inflation.",
    "Explain how a modern car engine works, from the fuel pump to the exhaust, in a way a curious teenager would follow.",
    "Describe the life cycle of a star like the sun from its birth in a nebula to its end as a white dwarf.",
    "Write a detailed guide to designing a small vegetable garden: soil, light, watering, and what to plant first.",
]
RU_PROSE = [
    "Напиши подробное объяснение, как устроен блокчейн: блоки, хеши, цепочка и зачем нужны майнеры.",
    "Расскажи подробно, почему меняются времена года и как наклон земной оси влияет на климат.",
    "Объясни, как устроен интернет: что происходит от ввода адреса в браузере до ответа сервера.",
    "Напиши эссе о том, зачем людям искусство и как оно менялось вместе с обществом.",
    "Подробно опиши, как работает иммунитет человека: врождённый и приобретённый, простыми словами.",
    "Расскажи, как готовить борщ, шаг за шагом: бульон, зажарка, свёкла, подача.",
    "Объясни, что такое инфляция, откуда она берётся и как влияет на сбережения и кредиты.",
    "Напиши рассказ о первом снеге в маленьком городке: утро, люди, звуки, настроение.",
]
REASON = [
    "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much does the ball cost? Explain.",
    "Сколько минут в году? Посчитай и объясни.",
    "If a train leaves at 3:45 PM and travels for 4 hours and 20 minutes, when does it arrive? Show your reasoning.",
    "Write a function that checks whether a string is a palindrome. Think it through first, then give the code.",
    "What is 17 × 24? Show the steps.",
    "Есть три корзины: в одной только яблоки, в другой только апельсины, в третьей смесь. Все этикетки неправильные. Можно ли, достав один фрукт из одной корзины, расставить этикетки верно? Объясни.",
    "Given a sorted array rotated at an unknown pivot, how would you find an element in O(log n)? Explain.",
    "Why does the sky appear blue? Explain the physics.",
    "I have two coins that total 30 cents. One of them is not a nickel. What are the two coins?",
    "Как найти цикл в односвязном списке за O(1) памяти? Объясни алгоритм.",
    "A farmer has chickens and cows: 30 heads and 74 legs in total. How many of each animal are there?",
    "Explain the difference between processes and threads, and when each is the better choice.",
    "Что будет, если бросить мяч с крыши 100-метрового дома? Сопротивлением воздуха можно пренебречь.",
    "How many trailing zeros does 100! have? Show the calculation.",
    "Explain how a hash table handles collisions, and when it should resize.",
    "Дана строка. Как найти самую длинную палиндромную подстроку за O(n²)? Опиши подход.",
]
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file of the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_dir", "description": "List a directory of the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the repository and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact snippet in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                      "new": {"type": "string"}},
                    "required": ["path", "old", "new"]}}},
]
SYSTEM = {
    "ru": "Ты — агент для работы с кодом в репозитории. Осматривай файлы и запускай команды инструментами. Отвечай по-русски.",
    "en": "You are a coding agent working in a repository. Inspect files and run commands with the tools. Answer in English.",
}
AGENT = [
    ("en", "The function below must return the n-th Fibonacci number, but it is far too slow for n = 60. Fix it.\n\n```python\ndef fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n```"),
    ("ru", "Этот код должен читать JSON-конфиг и брать значения по умолчанию, если файла нет. Вместо этого он падает. Разберись почему и исправь:\n\n```python\nimport json\ndef load(path):\n    return json.load(open(path))\n```"),
    ("en", "The tests in tests/test_parser.py fail after the last change. Look around the repository and find the cause."),
    ("ru", "В репозитории есть скрипт migrate.py. Посмотри, что он делает, и объясни, безопасно ли запускать его на проде."),
    ("en", "Add a --verbose flag to this command-line tool:\n\n```python\nimport sys\nfor a in sys.argv[1:]:\n    print(a)\n```"),
    ("en", "The HTTP client below hangs forever when the server does not answer. Add a timeout and two retries.\n\n```python\nimport urllib.request\ndef get(url):\n    return urllib.request.urlopen(url).read()\n```"),
    ("ru", "Напиши тесты для функции:\n\n```python\ndef div(a, b):\n    return a / b\n```"),
    ("en", "Analyse this query and propose indexes for it, explaining the trade-offs:\n\n```sql\nSELECT * FROM orders WHERE customer_id = 42 AND status = 'paid'\nORDER BY created_at DESC LIMIT 20;\n```"),
    ("ru", "Найди в проекте место, где читается переменная окружения DATABASE_URL, и предложи, как добавить проверку конфигурации при старте."),
    ("en", "This code is meant to rate-limit requests with a token bucket, but it lets bursts through. Find the bug:\n\n```python\nclass Bucket:\n    def __init__(self, rate):\n        self.rate = rate\n    def allow(self, n):\n        return n <= self.rate\n```"),
    ("en", "The worker below loses tasks when it crashes between dequeue and ack. Change the design so a task is never lost, and explain it."),
    ("ru", "Объясни, почему этот декоратор ломает рекурсию, и исправь его:\n\n```python\ndef memo(f):\n    cache = {}\n    def g(x):\n        if x not in cache:\n            cache[x] = f(x)\n        return cache[x]\n    return g\n```"),
    ("en", "Split this function into smaller ones and add type hints:\n\n```python\ndef process(d):\n    out = []\n    for k in d:\n        if d[k] and d[k] > 0:\n            out.append(k.upper())\n    return sorted(out)\n```"),
    ("ru", "Сначала посмотри структуру проекта, потом предложи план: как вынести конфигурацию из кода в файл и не сломать совместимость."),
    ("en", "This regular expression is meant to match ISO dates but also accepts '2024-13-45'. Fix it and add tests:\n\n```python\nimport re\nDATE = re.compile(r'\\d{4}-\\d{2}-\\d{2}')\n```"),
    ("ru", "Напиши функцию, которая читает большой CSV-файл построчно и не держит его в памяти, с обработкой ошибок и логированием."),
]
LANES = [
    {"name": "code", "prompts": B.TASKS[:32], "max_tokens": 400, "think": False, "tools": False},
    {"name": "prose-en", "prompts": EN_PROSE * 2, "max_tokens": 400, "think": False, "tools": False},
    {"name": "prose-ru", "prompts": RU_PROSE * 2, "max_tokens": 400, "think": False, "tools": False},
    {"name": "reason", "prompts": REASON, "max_tokens": 512, "think": True, "tools": False},
    {"name": "agent", "prompts": [(SYSTEM[lang], task) for lang, task in AGENT], "max_tokens": 768,
     "think": True, "tools": True},
    {"name": "structured", "prompts": [B.STRUCTURED] * 4, "max_tokens": 400, "think": False, "tools": False},
]

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out_path = args[0]
N = int(args[1]) if len(args) > 1 else 1
PASSES = int(args[2]) if len(args) > 2 else 1
SMOKE = "--smoke" in sys.argv


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


SAMPLING = {"temp": opt("--temp", 1.0), "top_p": opt("--top-p", 0.95), "top_k": opt("--top-k", 20)}
if SMOKE:
    for lane in LANES:
        lane["prompts"], lane["max_tokens"] = lane["prompts"][:2], 48


def metrics():
    req = urllib.request.Request(BASE + "/metrics", headers=H)
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if not line.startswith("vllm:") or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        base, _, labels = name.partition("{")  # the name and its {labels} are one word
        if base.endswith("_bucket"):
            continue
        out[(base, "{" + labels if labels else "")] = float(rest)
    return out


def pick(m, name):
    return sum(v for (k, _), v in m.items() if k == name)


def pick_pos(m, i):
    return sum(v for (k, labels), v in m.items() if k == POS and f'position="{i}"' in labels)


def load(m):
    return sum(v for (k, _), v in m.items() if k in ("vllm:num_requests_running", "vllm:num_requests_waiting"))


def wait_idle():  # nothing running or waiting, twice in a row; up to 3 min
    ok, t0 = 0, time.time()
    while time.time() - t0 < 180:
        ok = ok + 1 if load(metrics()) == 0 else 0
        if ok >= 2:
            return True
        time.sleep(1)
    return False


def one(lane, prompt, sampling, seed, max_tokens, out, idx):
    body = {"model": "qwen3.8", "messages": [], "max_tokens": max_tokens,
            "temperature": sampling["temp"], "top_p": sampling["top_p"], "top_k": sampling["top_k"],
            "seed": seed, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": lane["think"]}}
    if lane["tools"]:
        body["messages"].append({"role": "system", "content": prompt[0]})
        body["messages"].append({"role": "user", "content": prompt[1]})
        body["tools"] = TOOLS
    else:
        body["messages"].append({"role": "user", "content": prompt})
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time()
    r = {"ok": False, "completion_tokens": 0, "decode_tokens": 0, "t0": t0, "t_first": None, "t_last": None,
         "decode_tps": 0.0, "ttft_ms": None, "finish": None, "reasoning_tokens": 0}
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for line in resp:
                if not line.startswith(b"data: "):
                    continue
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    d = json.loads(payload)
                except Exception:
                    continue
                if d.get("usage"):
                    u = d["usage"]
                    r["completion_tokens"] = u.get("completion_tokens") or r["completion_tokens"]
                    r["reasoning_tokens"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                    continue
                ch = d.get("choices")
                if not ch:
                    continue
                delta = ch[0].get("delta", {}) or {}
                # a chunk of content, reasoning or a tool call: the same burst of tokens
                if delta.get("content") or delta.get("reasoning") or delta.get("tool_calls"):
                    now = time.time()
                    if r["t_first"] is None:
                        r["t_first"] = now
                    r["t_last"] = now
                r["finish"] = ch[0].get("finish_reason") or r["finish"]
        r["decode_tokens"] = max(0, r["completion_tokens"] - 1)
        r["ttft_ms"] = (r["t_first"] - t0) * 1000 if r["t_first"] else None
        if r["completion_tokens"] > 1 and r["t_last"] and r["t_first"] and r["t_last"] > r["t_first"]:
            r["ok"], r["decode_tps"] = True, r["decode_tokens"] / (r["t_last"] - r["t_first"])
    except Exception as e:
        r["err"] = repr(e)[:120]
    out[idx] = r


def wave(lane, prompts, n, sampling, seed0, max_tokens):
    """The prompts in batches of n. Returns (per-request results, each batch's
    aggregate decode tok/s, the sum of the per-request decode times)."""
    out = [None] * len(prompts)
    aggs, decode_s = [], 0.0
    for pos in range(0, len(prompts), n):
        batch = prompts[pos:pos + n]
        th = [threading.Thread(target=one, args=(lane, p, sampling, seed0 + pos + i, max_tokens, out, pos + i))
              for i, p in enumerate(batch)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        ok = [o for o in out[pos:pos + n] if o and o["ok"]]
        if ok:
            w = max(o["t_last"] for o in ok) - min(o["t_first"] for o in ok)
            if w > 0:
                aggs.append(sum(o["decode_tokens"] for o in ok) / w)
            decode_s += sum(o["t_last"] - o["t_first"] for o in ok)
        if pos + n < len(prompts):
            time.sleep(1.0)
    return out, aggs, decode_s


def lane_run(lane, n, sampling, seed0):
    """One lane: idle server, a sampled warm-up wave at the same concurrency,
    the counters at both ends of the measured waves."""
    rec = {"lane": lane["name"], "n": len(lane["prompts"]), "idle": wait_idle()}
    warm = wave(lane, lane["prompts"][:n], n, sampling, seed0 + 500_000, 32)
    rec["warmup_ok"] = f"{sum(1 for o in warm[0] if o and o['ok'])}/{len(warm[0])}"
    time.sleep(2)
    m0 = metrics()
    t0 = time.time()
    res, aggs, decode_s = wave(lane, lane["prompts"], n, sampling, seed0, lane["max_tokens"])
    time.sleep(1.5)  # the counters are pulled by the stats loop, not pushed
    m1 = metrics()
    ok = [o for o in res if o and o["ok"]]
    # the counters are read as floats; they are counts
    gen = round(pick(m1, GEN) - pick(m0, GEN))
    dr, ac = round(pick(m1, DRAFTS) - pick(m0, DRAFTS)), round(pick(m1, ACCEPTED) - pick(m0, ACCEPTED))
    steps, dtok = dr, round(pick(m1, DTOK) - pick(m0, DTOK))
    tokens = sum(o["completion_tokens"] for o in ok)
    finish = {}
    for o in ok:
        finish[o["finish"]] = finish.get(o["finish"], 0) + 1
    rec.update({
        "ok": len(ok), "errors": [o["err"] for o in res if o and not o["ok"]],
        "tokens": tokens, "reasoning_tokens": sum(o["reasoning_tokens"] for o in ok),
        "steps": steps, "draft_tokens": dtok, "accepted": ac,
        "acceptance": ac / dtok if dtok else None,  # accepted draft tokens of the K a step proposes
        "per_pos": [(pick_pos(m1, i) - pick_pos(m0, i)) / steps if steps else None for i in range(K)],
        "tokens_per_step": tokens / steps if steps else None,  # with the token the step samples itself
        "ms_per_step": 1000 * decode_s / steps if steps and n == 1 else None,
        "decode_tps_median": statistics.median(o["decode_tps"] for o in ok) if ok else None,
        "aggregate_tps": statistics.median(aggs) if aggs else None,  # a batch: its decode tokens over its window
        "ttft_ms_median": statistics.median(o["ttft_ms"] for o in ok if o["ttft_ms"] is not None) if ok else None,
        "wall": time.time() - t0, "finish": finish,
        "foreign_requests": round(pick(m1, DONE) - pick(m0, DONE)) - len(lane["prompts"]),
        "foreign_tokens": gen - tokens,
    })
    return rec


def summarize(recs):
    tokens, drafts, accepted = sum(r["tokens"] for r in recs), sum(r["draft_tokens"] for r in recs), sum(r["accepted"] for r in recs)
    tps = [r["decode_tps_median"] for r in recs if r["decode_tps_median"]]
    return {"tokens": tokens, "drafts": drafts, "accepted": accepted, "acceptance": accepted / drafts if drafts else None,
            "tokens_per_step": tokens / sum(r["steps"] for r in recs) if drafts else None,
            "decode_tps_mean": sum(tps) / len(tps) if tps else None,
            "foreign": sum(1 for r in recs if r["foreign_requests"] or abs(r["foreign_tokens"]) > 8),
            "errors": sum(len(r["errors"]) for r in recs)}


doc = {"n": N, "passes": PASSES, "sampling": SAMPLING, "smoke": SMOKE, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "results": []}
for p in range(PASSES):
    recs = []
    for li, lane in enumerate(LANES):
        rec = lane_run(lane, N, SAMPLING, 1_000_000 * p + 10_000 * li)
        recs.append(rec)
        print(f"pass {p + 1} N={N} {rec['lane']:<10} ok {rec['ok']}/{rec['n']} tokens {rec['tokens']:>6} "
              f"acceptance {(rec['acceptance'] or 0):6.1%} per pos {' '.join(f'{(x or 0):.2f}' for x in rec['per_pos'])} "
              f"tok/step {rec['tokens_per_step'] or 0:.2f} ms/step {rec['ms_per_step'] or 0:5.1f} "
              f"per-req {rec['decode_tps_median'] or 0:6.1f} tok/s aggregate {rec['aggregate_tps'] or 0:7.1f} tok/s "
              f"finish {rec['finish']} foreign {rec['foreign_requests']}/{rec['foreign_tokens']:+d}", flush=True)
    s = summarize(recs)
    print(f"pass {p + 1} N={N} TOTAL: acceptance {s['acceptance']:.1%} tok/step {s['tokens_per_step']:.2f} "
          f"per-req mean {s['decode_tps_mean']:.1f} tok/s; lanes with foreign traffic {s['foreign']}; errors {s['errors']}",
          flush=True)
    doc["results"].append({"pass": p, "lanes": recs, "total": s})
with open(out_path, "w") as f:
    json.dump(doc, f)
print(f"wrote {out_path}")
