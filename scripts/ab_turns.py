#!/usr/bin/env python3
"""What a REAL multi-turn conversation re-prefills each turn (live server).

Turn N+1's messages = turn N's messages + the assistant's reply + a new user
message, i.e. how an agent talks to the API. For every turn: prompt tokens,
cached tokens, tokens actually re-prefilled, TTFT, reply length - next to the
ideal (just the new user message).

usage: python3 ab_turns.py <tag> [first_msg_tokens] [reply_max_tokens]
"""
import json
import os
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "turns"
first_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
reply_max = int(sys.argv[3]) if len(sys.argv) > 3 else 600
OUT = "/root/qwen38fn/runs/mnbt-ab"

m.wait_quiet()


def chat(messages, max_tokens):
    body = {
        "model": m.MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = m.urllib.request.Request(
        m.BASE + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=m.hdr(sse=True)
    )
    t0 = time.time()
    ttft = None
    usage, parts, finish = {}, [], None
    with m.urllib.request.urlopen(req, timeout=3600) as r:
        t_hdr = time.time()
        for raw in r:
            line = raw.decode("utf-8", "replace")
            if not line.startswith("data: "):
                continue
            p = line[6:].strip()
            if p == "[DONE]":
                break
            try:
                d = json.loads(p)
            except ValueError:
                continue
            if d.get("usage"):
                usage = d["usage"]
                continue
            ch = d.get("choices")
            if not ch:
                continue
            if ch[0].get("finish_reason"):
                finish = ch[0]["finish_reason"]
            delta = ch[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if ttft is None:
                    ttft = time.time()
                parts.append(txt)
    det = usage.get("prompt_tokens_details") or {}
    return {
        "ttft": (ttft - t0) if ttft else None,
        "t_hdr": t_hdr - t0,
        "total": time.time() - t0,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": det.get("cached_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens"),
        "finish": finish,
        "text": "".join(parts),
    }


def user_tokens(text):
    """Tokens of one user message as rendered by the chat template."""
    body = {"model": m.MODEL, "messages": [{"role": "user", "content": text}], "add_special_tokens": False}
    req = m.urllib.request.Request(m.BASE + "/tokenize", data=json.dumps(body).encode("utf-8"), headers=m.hdr())
    with m.urllib.request.urlopen(req, timeout=600) as r:
        return len(json.loads(r.read().decode("utf-8"))["tokens"])


ASKS = [
    "In about 500 words, describe how you would organize and audit the records above. Plain text.",
    "Write a Python function that validates one record line of the kind above, with a docstring and three examples.",
    "List the ten most likely causes of inventory mismatch in a warehouse like this, two sentences each.",
    "Draft a short SQL schema (three tables) for these records and explain the indexes you would add.",
    "Summarize everything discussed so far in this conversation in about 400 words.",
]

if __name__ == "__main__":
    res = {"tag": tag, "first_tokens": first_tokens, "reply_max": reply_max, "turns": []}
    doc = m.filler(first_tokens, f"turns-{first_tokens}")
    msgs = [{"role": "user", "content": doc + "\n\nReply with the single word OK."}]
    print(f"== {tag}: first message ~{first_tokens} tokens, replies capped at {reply_max}", flush=True)
    for i in range(len(ASKS) + 1):
        if i == 0:
            r = chat(msgs, 2)
            new_user = r["prompt_tokens"]
        else:
            content = m.gen_text(1200, f"turn-user-{i}") + "\n\n" + ASKS[i - 1]
            msgs.append({"role": "user", "content": content})
            new_user = user_tokens(content)
            r = chat(msgs, reply_max)
            msgs.append({"role": "assistant", "content": r["text"]})
        new = r["prompt_tokens"] - r["cached_tokens"]
        prev_total = res["turns"][-1]["prompt_tokens_total"] if res["turns"] else 0
        rec = dict(r)
        rec.update(
            turn=i + 1,
            new_user_tokens=new_user,
            new=new,
            prompt_tokens_total=r["prompt_tokens"],
            reply_tokens=r["completion_tokens"],
            extra_over_ideal=new - new_user - (prev_reply if i else 0),
        )
        res["turns"].append(rec)
        print(
            f"turn {i + 1}: prompt={r['prompt_tokens']} cached={r['cached_tokens']} new={new} "
            f"(new user msg ~{new_user} tok) | reply={r['completion_tokens']} tok finish={r['finish']} | "
            f"ttft={r['ttft']:.3f}s hdr={r['t_hdr']:.3f}s",
            flush=True,
        )
        prev_reply = 0  # the reply is part of turn N+1's prompt only if the cache kept it
        time.sleep(2)

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{tag}-turns.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print(f"wrote {OUT}/{tag}-turns.json", flush=True)
