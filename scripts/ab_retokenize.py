#!/usr/bin/env python3
"""Does an assistant reply re-tokenize to the SAME token ids when it comes
back inside the next turn's prompt? (live server, read-only)

The prefix cache can only be reused up to the first token id that differs
between "what the model generated" and "what the next request's prompt
contains". This probe generates replies with token ids exposed
(return_tokens_as_token_ids), renders the next turn with the server's own
chat template (/tokenize with messages) and compares the id sequences.

usage: python3 ab_retokenize.py <tag> [thinking:0|1] [samples]
"""
import json
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "retok"
thinking = (sys.argv[2] == "1") if len(sys.argv) > 2 else False
nsamples = int(sys.argv[3]) if len(sys.argv) > 3 else 8

m.wait_quiet()

TASKS = [
    ("ru", "Напиши развёрнутый анализ (около 400 слов): почему в больших инвентаризационных системах расходятся учётные и фактические остатки. Без списков и заголовков."),
    ("ru2", "Подробно расскажи (около 350 слов) об истории виноделия в Грузии, связный текст."),
    ("en", "Explain in about 400 words, as plain prose, how a JIT compiler decides what to optimize. No lists, no headings."),
    ("code", "Write a complete Python module (docstrings, three functions with type hints, a small demo under __main__) that parses the ISO 8601 duration format. Output only code."),
    ("json", 'Return ONLY a JSON object (no prose, no markdown fences) describing a warehouse: keys "name", "aisles" (array of 6 objects with "id", "bins", "items" (array of 5 strings)), "open_hours", "metadata" (object with 4 keys).'),
    ("mix", "Напиши 300 слов: сравни два подхода к хранению индексов в памяти (B-дерево и хэш-таблица), приведи по одному короткому примера кода на Python внутри текста."),
    ("nums", "Write 250 words of plain prose that naturally includes at least fifteen numbers between 1000 and 999999, six percentages and four ISO dates."),
    ("short", "Ответь тремя предложениями, что такое кэш-попадание."),
]


def chat_ids(messages, max_tokens, temperature):
    body = {
        "model": m.MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1 if temperature == 0 else 0.95,
        "top_k": 1 if temperature == 0 else 20,
        "logprobs": True,
        "top_logprobs": 1,
        "return_tokens_as_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    d = m.post("/v1/chat/completions", body, timeout=1800)
    ch = d["choices"][0]
    msg = ch["message"]
    ids = []
    for item in (ch.get("logprobs") or {}).get("content") or []:
        tok = item.get("token") or ""
        if tok.startswith("token_id:"):
            ids.append(int(tok.split(":", 1)[1]))
        else:
            ids.append(None)
    return {
        "ids": ids,
        "text": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "finish": ch.get("finish_reason"),
        "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
    }


def tokenize_messages(messages, max_tokens_hint=None):
    body = {
        "model": m.MODEL,
        "messages": messages,
        "add_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = m.urllib.request.Request(m.BASE + "/tokenize", data=json.dumps(body).encode("utf-8"), headers=m.hdr())
    with m.urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))["tokens"]


rows = []
print(
    f"== {tag}: thinking={'on' if thinking else 'off'}; identity = the reply's generated ids appear verbatim "
    f"after the prompt ids in the next turn's rendered prompt",
    flush=True,
)
print("  task  | temp | gen tok | ids seen | identical | first mismatch at | note", flush=True)
for temp in (0.0, 1.0):
    for name, task in TASKS[:nsamples]:
        msgs = [{"role": "user", "content": task}]
        ids_a = tokenize_messages(msgs)
        r = chat_ids(msgs, 700, temp)
        assistant = {"role": "assistant", "content": r["text"]}
        if thinking and r["reasoning"]:
            assistant["reasoning_content"] = r["reasoning"]
        msgs2 = msgs + [assistant, {"role": "user", "content": "Спасибо. Продолжи: что ещё важно учесть?"}]
        ids_b = tokenize_messages(msgs2)
        gen = r["ids"]
        unknown = sum(1 for x in gen if x is None)
        expect = ids_a + [x for x in gen if x is not None]
        # ids_b legitimately continues past the reply (next user turn): only a
        # difference INSIDE expect counts; a shorter ids_b counts at its end.
        mismatch = next((i for i, (x, y) in enumerate(zip(expect, ids_b)) if x != y), None)
        if mismatch is None and len(ids_b) < len(expect):
            mismatch = len(ids_b)
        prefix_ok = ids_b[: len(ids_a)] == ids_a
        if not prefix_ok:
            note = "PROMPT ITSELF DIFFERS"
            identical = False
            at = "prompt"
        elif mismatch is None:
            identical, at, note = True, "-", ""
        else:
            identical = False
            at = f"{mismatch - len(ids_a)}/{len(gen)}"
            note = f"gen tokens {gen[mismatch - len(ids_a) - 1:mismatch - len(ids_a) + 2]} vs prompt {ids_b[mismatch - 1:mismatch + 2]}"
        row = {
            "task": name, "temp": temp, "gen_tokens": len(gen), "ids_seen": len(gen) - unknown,
            "identical": identical, "first_mismatch_rel": None if mismatch is None else mismatch - len(ids_a),
            "finish": r["finish"], "note": note,
        }
        rows.append(row)
        print(
            f"  {name:5s} | {temp:4.1f} | {len(gen):7d} | {len(gen) - unknown:8d} | {str(identical):9s} | {at:17s} | {note[:70]}",
            flush=True,
        )
        time.sleep(1.5)

ok = [r for r in rows if r["identical"]]
print(f"\nidentical: {len(ok)}/{len(rows)}  (temp 0: {sum(1 for r in rows if r['identical'] and r['temp'] == 0)}/"
      f"{sum(1 for r in rows if r['temp'] == 0)}, temp 1: {sum(1 for r in rows if r['identical'] and r['temp'] == 1)}/"
      f"{sum(1 for r in rows if r['temp'] == 1)})", flush=True)
with open(f"/root/qwen38fn/runs/mnbt-ab/{tag}-retok.json", "w", encoding="utf-8") as f:
    json.dump(rows, f)
