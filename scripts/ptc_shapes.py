"""ptc_shapes.py - the conversations the prefix tokenization cache is gated
with, shared by the two gates of 2026-12-06: ptc_gate.py (a side container,
the served tokenizer, every id compared) and ptc_live.py (the serving
container over HTTP, the cache's own self-checks and counters).

build_shapes(text) -> [(name, messages, chat_template_kwargs)]. A request
ends with a user's turn or a tool's result - the template refuses the other
prefixes - so every such prefix of a conversation is one prompt.
"""
from __future__ import annotations

import random

RU = ("проверь логи сервера и найди причину ошибки в конфигурации запросы база данных пользователь "
      "модуль функция тест сборка релиз версия документация пример задача время память диск сеть пакет "
      "настройки политика доступ ключ шифрование резервная копия восстановление производительность "
      "задержка пропускная способность обновление зависимость контейнер образ реестр кластер").split()
EN = ("please summarize the following function and explain why the tests fail deploy rollback review "
      "pull request commit branch merge conflict pipeline cache latency throughput benchmark baseline "
      "regression kernel buffer scheduler queue worker thread socket stream shard replica quorum").split()
CODE = [
    "def f(x):\n    return x * 2 + 1  # a comment\n",
    "SELECT id, name FROM users WHERE active = 1 ORDER BY name;\n",
    '{"name": "get_weather", "arguments": {"city": "Paris", "units": "celsius"}}\n',
    "git rebase --onto main~3 main feature/x && echo 'ok' | tee -a log.txt\n",
    "if (err != null) { rollback(err); throw new Error('boom'); }\n",
    '<div class="a" id="b"> &amp; text </div>\n',
    "for (let i = 0; i < n; ++i) { acc += xs[i] * ws[i]; }\n",
]
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "run_sql", "description": "Run a read-only SQL query",
     "parameters": {"type": "object", "properties": {"sql": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["sql"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
LIVE_REF = ("prose v0 c0", "prose v2 c1", "tools c0", "77k", "1M")  # whose last prompts ptc_gate.py writes out for ptc_live.py
ARGS = {"get_weather": {"city": "Екатеринбург", "days": 3}, "run_sql": {"sql": "SELECT 1", "limit": 10},
        "read_file": {"path": "/etc/hosts"}}


class Text:
    """Deterministic text of about so many tokens: prose in two languages and code."""

    def __init__(self, seed: int = 5) -> None:
        self.rng = random.Random(seed)

    def of_tokens(self, ntok: int) -> str:
        parts: list[str] = []
        got = 0
        while got < ntok:
            r = self.rng.random()
            if r < 0.08:
                s = self.rng.choice(CODE)
            elif r < 0.5:
                s = " ".join(self.rng.choice(RU) for _ in range(self.rng.randint(8, 30))) + ".\n"
            else:
                s = " ".join(self.rng.choice(EN) for _ in range(self.rng.randint(8, 30))) + ".\n"
            parts.append(s)
            got += self.rng.randint(15, 60) if r >= 0.08 else 12
        return "".join(parts)


def build_shapes(text: Text, *, big: bool, million_tokens: float = 1.0) -> list[tuple[str, list[dict], dict]]:
    """The conversations: prose with thinking kept or dropped and at two efforts,
    tool calls, one of about 77k tokens and (big) one of about a million."""
    system = "Ты — старший инженер сопровождения. Отвечай по-русски, кратко и по делу.\n\n" + text.of_tokens(600)
    shapes: list[tuple[str, list[dict], dict]] = []

    # 1. prose with thinking kept: user / assistant with and without reasoning
    for variant, kw in enumerate(({"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "xhigh"},
                                  {"enable_thinking": True, "preserve_thinking": False},
                                  {"enable_thinking": False, "preserve_thinking": True},
                                  {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "low"})):
        for conv in range(3):
            rng = random.Random(100 * variant + conv)
            msgs = [{"role": "system", "content": system + f"\n\nВариант {variant}, разговор {conv}."}]
            for turn in range(14):
                msgs.append({"role": "user", "content": text.of_tokens(rng.randint(400, 3500))})
                m = {"role": "assistant", "content": text.of_tokens(rng.randint(300, 2500))}
                if rng.random() < 0.7:
                    m["reasoning_content"] = text.of_tokens(rng.randint(200, 1500))
                msgs.append(m)
            shapes.append((f"prose v{variant} c{conv}", msgs, dict(kw)))

    # 2. tool calls: declared tools, calls with arguments, results of many tokens
    for conv in range(4):
        rng = random.Random(500 + conv)
        msgs = [{"role": "system", "content": system + f"\n\nИнструменты, разговор {conv}."}]
        for turn in range(7):
            msgs.append({"role": "user", "content": text.of_tokens(rng.randint(200, 1200))})
            for call in range(rng.randint(1, 3)):
                tool = rng.choice(TOOLS)["function"]["name"]
                msgs.append({"role": "assistant", "content": "", "reasoning_content": text.of_tokens(rng.randint(100, 600)),
                             "tool_calls": [{"id": f"call_{turn}_{call}", "type": "function", "function": {"name": tool, "arguments": ARGS[tool]}}]})
                msgs.append({"role": "tool", "name": tool, "tool_call_id": f"call_{turn}_{call}", "content": text.of_tokens(rng.randint(1500, 6000))})
            msgs.append({"role": "assistant", "content": text.of_tokens(rng.randint(300, 1500)), "reasoning_content": text.of_tokens(200)})
        shapes.append((f"tools c{conv}", msgs, {"tools": TOOLS, "enable_thinking": True, "preserve_thinking": True}))

    # 3. one long conversation: about 77k tokens, then (big) about a million
    rng = random.Random(9)
    msgs = [{"role": "system", "content": system}]
    for turn in range(14):
        msgs.append({"role": "user", "content": text.of_tokens(2600)})
        msgs.append({"role": "assistant", "content": text.of_tokens(2400), "reasoning_content": text.of_tokens(500)})
    shapes.append(("77k", msgs, {"enable_thinking": True, "preserve_thinking": True}))
    if big:
        k = million_tokens  # 1.0 gives about 972k tokens with this generator
        msgs = [{"role": "system", "content": system}]
        for turn in range(16):
            msgs.append({"role": "user", "content": text.of_tokens(int(51000 * k))})
            msgs.append({"role": "assistant", "content": text.of_tokens(int(32400 * k)), "reasoning_content": text.of_tokens(int(2700 * k))})
        shapes.append(("1M", msgs, {"enable_thinking": True, "preserve_thinking": True}))
    return shapes


def ends(msgs: list[dict]) -> list[int]:
    """The lengths of the prefixes of `msgs` a request can end with."""
    return [k for k in range(1, len(msgs) + 1) if msgs[k - 1]["role"] in ("user", "tool")]
