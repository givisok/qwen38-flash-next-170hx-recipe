#!/usr/bin/env python3
"""chat_turns_probe.py <tag> [turns=16] [shapes=plain,tools] - a growing conversation through
/v1/chat/completions, turn by turn: every turn sends the whole history, as an
agent does. Per turn: the time to the response headers (the API process: body,
template, tokenization, hand-over), to the first token, the prompt's tokens and
how many the engine had cached.

Two conversations: A grows turn by turn (what the prefix tokenization cache
serves: the head of every turn is the head of the one before); B, C, D are new
to the server and as long as A's last turn (a miss there: the full tokenization
beside the cached one, on the same boot). Without the cache A's turns cost what
B's does; with it they cost the new text only.

A second pair with tools declared and tool calls in the history. The key stays
in ab_batt's helper. Lines start with CT |. Written for 2026-12-06.
"""
import json
import statistics
import urllib.error
import sys
import time
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "run_sql", "description": "Run a read-only SQL query",
     "parameters": {"type": "object", "properties": {"sql": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["sql"]}}},
]


def chat(messages, tools=None, max_tokens=8):
    """One streamed chat completion -> time to the headers, to the first token, the usage."""
    body = {
        "model": ab_batt.MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        ab_batt.BASE + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=ab_batt.hdr(sse=True),
    )
    t0 = time.time()
    t_hdr = ttft = None
    usage = {}
    try:
        resp = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"CT | {len(json.dumps(body)) // 1024} KiB body: HTTP {e.code}: {e.read()[:400]!r}")
    with resp as r:
        t_hdr = time.time()
        for raw in r:
            if not raw.startswith(b"data: "):
                continue
            p = raw[6:].decode("utf-8", "replace").strip()
            if p == "[DONE]":
                break
            try:
                d = json.loads(p)
            except ValueError:
                continue
            if d.get("usage"):
                usage = d["usage"]
                continue
            ch = d.get("choices") or []
            delta = (ch[0].get("delta") or {}) if ch else {}
            if ttft is None and (delta.get("content") or delta.get("reasoning") or delta.get("tool_calls")):
                ttft = time.time()
    return {
        "t_hdr": None if t_hdr is None else t_hdr - t0,
        "ttft": None if ttft is None else ttft - t0,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def history(seed, turns, with_tools):
    """A conversation of `turns` user turns; every assistant turn answers with a tool call."""
    rng = seed * 1000
    msgs = [{"role": "system", "content": ab_batt.gen_text(300, f"ct-{seed}-system")}]
    for t in range(turns):
        msgs.append({"role": "user", "content": ab_batt.gen_text(2300, f"ct-{rng}-{t}-user")})
        if with_tools:
            name = "get_weather" if t % 2 else "run_sql"
            args = {"city": "Екатеринбург", "days": 2} if name == "get_weather" else {"sql": "SELECT 1", "limit": 5}
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{seed}_{t}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
            msgs.append({"role": "tool", "tool_call_id": f"call_{seed}_{t}", "name": name,
                         "content": ab_batt.gen_text(2100, f"ct-{rng}-{t}-tool")})
        else:
            msgs.append({"role": "assistant", "content": ab_batt.gen_text(2100, f"ct-{rng}-{t}-assistant")})
    return msgs


def med(xs, k=3):
    """median / min / p90 in ms; a turn without a first token has no ttft."""
    xs = sorted(x * 1000 for x in xs if x is not None)
    if not xs:
        return "       - /        - /        -"
    return f"{statistics.median(xs):7.1f} / {xs[0]:7.1f} / {xs[min(len(xs) - 1, int(len(xs) * 0.9))]:7.1f}"


def ms(x):
    return "     -" if x is None else f"{x * 1000:6.1f}"


def num(x):
    return "     -" if x is None else f"{x:6d}"


def run(tag, turns):
    out = {"tag": tag, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "shapes": {}}
    wanted = (sys.argv[3] if len(sys.argv) > 3 else "plain,tools").split(",")
    for shape, with_tools in ((s_, s_ == "tools") for s_ in wanted):
        tools = TOOLS if with_tools else None
        # A: grows turn by turn; messages end with the user turn of the moment
        full = history(1, turns, with_tools)
        step = 3 if with_tools else 2
        ends = [2 + i * step for i in range(turns)]   # indexes into `full` of each user turn + 1
        grows = []
        for end in ends:
            r = chat(full[:end], tools)
            grows.append(r)
        last = ends[-1]
        print(f"CT | {tag} {shape}: A growing, {turns} turns, the last {grows[-1]['prompt_tokens']} tokens "
              f"(engine cached {grows[-1]['cached']}):", flush=True)
        for r, end in list(zip(grows, ends))[-6:]:
            print(f"CT | {tag} {shape}:   turn ending at message {end:3d}: {num(r['prompt_tokens'])} tokens, "
                  f"cached {num(r['cached'])} | hdr {ms(r['t_hdr'])} ms | ttft {ms(r['ttft'])} ms", flush=True)
        # the last turn of A again: known to the server
        again = [chat(full[:last], tools) for _ in range(10)]
        print(f"CT | {tag} {shape}: A last turn resent x10: hdr {med([r['t_hdr'] for r in again])} | ttft {med([r['ttft'] for r in again])} ms (median / min / p90)", flush=True)
        # B, C, D: conversations new to the server, as long as A's last turn
        fresh = []
        for seed in (2, 3, 4):
            other = history(seed, turns, with_tools)
            fresh.append(chat(other[:last], tools))
            time.sleep(0.3)
        print(f"CT | {tag} {shape}: B C D new, as long: hdr {med([r['t_hdr'] for r in fresh])} | ttft {med([r['ttft'] for r in fresh])} ms; "
              f"tokens {fresh[0]['prompt_tokens']}", flush=True)
        # and the same B again: a conversation the server has now seen once
        other = history(2, turns, with_tools)
        known = [chat(other[:last], tools) for _ in range(5)]
        print(f"CT | {tag} {shape}: B resent x5: hdr {med([r['t_hdr'] for r in known])} | ttft {med([r['ttft'] for r in known])} ms", flush=True)
        out["shapes"][shape] = {"grows": grows, "again": again, "fresh": fresh, "known": known}
    path = f"/root/qwen38fn/runs/nd/logs/chat-turns-{tag}.json"
    try:  # a run of this tag with other shapes keeps theirs
        with open(path, encoding="utf-8") as f_:
            earlier = json.load(f_).get("shapes", {})
    except (OSError, ValueError):
        earlier = {}
    earlier.update(out["shapes"])
    out["shapes"] = earlier
    with open(path, "w", encoding="utf-8") as f_:
        json.dump(out, f_)
    print(f"CT | {tag}: wrote {path}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
