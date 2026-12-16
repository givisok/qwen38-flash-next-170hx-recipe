#!/usr/bin/env python3
"""decode-consistency.py <tag> [max_tokens=150] - the target's next-token
distributions along a greedy continuation, read twice on the same boot:
as the server reports them while DECODING (the verify passes of speculative
decoding, K+1 tokens per request) and TEACHER-FORCED in one prefill pass over
the same tokens. For one model function the two readings agree to kernel
rounding at every position; where they part, decode computes another function
than prefill - and the teacher-forced gate of a trial (prefill only) cannot
see it. Runs on whatever serves: the Hermes prompt of hermes-raw.py (the
decision points of the call's shape) and three plain chat asks.

  python3 decode-consistency.py <tag>        reads, prints, writes
                                            runs/jump-next/dc-<tag>.json
  python3 decode-consistency.py --compare <a.json> <b.json>
      the same prompts on two boots: along the common greedy prefix, the
      decode-mode readings against each other and the prefill-mode readings
      against each other, each with its own decode-vs-prefill gap

The key reads for one position: "gap" = the chosen token's logprob as decoded
minus the same token's logprob teacher-forced; "spread" = the largest
absolute difference over the tokens both readings list; "flip" = the two
readings disagree on the argmax (the next greedy token depends on the path).

A third reading, on the Hermes prompt only: the same 16 positions computed by
prefill chunks of 1 to 64 tokens (the prefix cache serves the units below
them; every reading has its own salted prompt, so the cache is not shared)
against the full prefill - what the shape of the batch alone does to the
function, size by size. Two servers are then compared reading by reading.

Knobs: DC_FAMILIES (4: chunk sizes 1-64), DC_QUICK (set: no chunk reading),
DC_SALT (the first salt; default the UTC time - a base must be new to the
server), DC_SALT_ROWS (set: the four prompts too are read with a salt of
their own before the chat template - base + 1000 and on, apart from the 64
salts of the chunk table, so that salt bases less than 1000 apart never
share one; the rows along the greedy continuation are a cold first ask on
every boot and two servers read them like for like; the chunk table keeps
the plain prompt),
DC_OUT (where dc-<tag>.json goes; for the mock test
tests/dcprobe-mock-test.sh, which runs the probe on tests/stubs/dc-server.py).
Read on production first (2026-12-15, 10:46-11:00 MSK): runs/trial-64-20261215.txt.
"""

import json
import math
import os
import sys
import time
import urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("QWEN38FN_API_KEY", "")}
MODEL = "qwen3.8"
K = 20
OUT_DIR = os.environ.get("DC_OUT", "/root/qwen38fn/runs/jump-next")  # where dc-<tag>.json goes
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name."},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "search_docs", "description": "Search the product documentation.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"]}}},
]
HERMES = ('<tool_call>\n{"name": "get_weather", "arguments": '
          '{"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>')
# (name, messages, tools, chat_template_kwargs)
FAMILIES = int(os.environ.get("DC_FAMILIES", "4"))  # the chunk reading: families of 16 chunk sizes (1-16, 17-32, ...)
DC_QUICK = os.environ.get("DC_QUICK", "")           # set: the chunk reading skipped
DC_SALT_ROWS = os.environ.get("DC_SALT_ROWS", "")     # set: the rows read with a salted prompt too
# the salts start here: a base never used before on the server (the cache
# keeps a salt's units for hours); the same base on two servers reads the
# same salted prompts - production first, the candidate from its empty cache
SALT_BASE = int(os.environ.get("DC_SALT", "0")) or int(time.strftime("%d%H%M%S", time.gmtime()))


PROMPTS = [
    ("hermes", [{"role": "system", "content": "You are an assistant with tools. Use them whenever they answer the question. Format tool calls exactly as in the earlier turn."},
                {"role": "user", "content": "What's the weather in Rome right now? I need it in fahrenheit."},
                {"role": "assistant", "content": HERMES},
                {"role": "user", "content": "Thanks. Now the same for Paris, in celsius."}],
     TOOLS, {"enable_thinking": False}),
    ("ru", [{"role": "user", "content": "Объясни коротко, почему небо голубое, и назови два заблуждения об этом."}],
     None, {"enable_thinking": False}),
    ("en", [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring."}],
     None, {"enable_thinking": False}),
    ("think", [{"role": "user", "content": "У фермера 17 овец. Все, кроме девяти, убежали. Сколько осталось и почему?"}],
     None, {"enable_thinking": True}),
]


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tid(s):
    """A token as the server prints it with return_tokens_as_token_ids."""
    if isinstance(s, int):
        return s
    if s.startswith("token_id:"):
        return int(s[len("token_id:"):])
    if s.isdigit():  # prompt_logprobs comes back keyed by the id as a decimal string
        return int(s)
    return s


def val(v):
    """The logprob of one entry: a float as decoded, a Logprob object as
    teacher-forced (prompt_logprobs maps the token id to {logprob, rank, ...})."""
    return v["logprob"] if isinstance(v, dict) else v


def stack():
    """the image and the start of the container that serves (none found: on a stub)"""
    import subprocess
    try:
        img = subprocess.run(["docker", "inspect", "-f", "{{.Config.Image}}", "qwen-intel"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}", "qwen-intel"],
                            capture_output=True, text=True, timeout=20).stdout.strip()[:19]
    except (OSError, subprocess.SubprocessError):
        return "no docker here"
    return f"{img} started {st}" if img else "no serving container found"


def read_prompt(name, messages, tools, kwargs):
    body = {"model": MODEL, "messages": messages, "chat_template_kwargs": kwargs}
    if tools:
        body["tools"] = tools
    return post("/tokenize", body)["tokens"]


def salt_tokens(k):
    """A numbered comment before the chat template, as token ids."""
    return post("/tokenize", {"model": MODEL, "prompt": f"<!-- {k:09d} -->\n",
                              "add_special_tokens": False})["tokens"]


def one(name, ids, max_tokens, families=FAMILIES, plain=None):
    t0 = time.time()
    a = post("/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": max_tokens,
                                 "temperature": 0, "logprobs": K,
                                 "return_tokens_as_token_ids": True})
    ch = a["choices"][0]
    lp = ch["logprobs"]
    gen = [tid(t) for t in lp["tokens"]]
    m = len(gen)
    rows = []
    if m:
        b = post("/v1/completions", {"model": MODEL, "prompt": ids + gen, "max_tokens": 1,
                                     "temperature": 0, "logprobs": 1, "prompt_logprobs": K})
        forced = b["choices"][0]["prompt_logprobs"]
        n = len(ids)
        for j in range(m):
            dec = {tid(t): val(v) for t, v in (lp["top_logprobs"][j] or {}).items()}
            dec[gen[j]] = lp["token_logprobs"][j]
            pre = forced[n + j] or {}
            pre = {tid(t): val(v) for t, v in pre.items()}
            both = set(dec) & set(pre)
            gap = dec[gen[j]] - pre[gen[j]] if gen[j] in pre else float("nan")
            spread = max((abs(dec[t] - pre[t]) for t in both), default=float("nan"))
            d1 = max(dec, key=dec.get) if dec else None
            p1 = max(pre, key=pre.get) if pre else None
            margin = (pre[p1] - pre[gen[j]]) if (p1 in pre and gen[j] in pre) else float("nan")
            rows.append({"j": j, "chosen": gen[j], "dec": dec[gen[j]], "pre": pre.get(gen[j]),
                         "gap": gap, "spread": spread, "dec_top": d1, "pre_top": p1,
                         "flip": d1 != p1, "margin": margin, "n_both": len(both),
                         "dec_top_lp": dec.get(d1), "pre_top_lp": pre.get(p1)})
    source = ids if plain is None else plain      # the chunk table is always read on the plain prompt
    chunk = None if DC_QUICK else (shape_table(source, families) if len(source) >= 100 else None)
    return {"prompt_tokens": len(ids), "generated": m, "rows": rows, "chunk": chunk, "salt_len": len(ids) - len(source),
            "finish": a["choices"][0].get("finish_reason"), "seconds": round(time.time() - t0, 1),
            "text_head": a["choices"][0]["text"][:120]}


def shape_table(ids, families):
    """The same position computed by prefill chunks of other sizes. The last
    16 prompt positions, each read as the first generated token of a request
    whose earlier 16-token units the prefix cache serves: with the units cut
    `c` tokens below the position the prefill computes a chunk of exactly `c`
    tokens - the shapes generation runs at (K+1 per request in the verify
    passes; 14 when a cached prompt is asked again). A request with
    prompt_logprobs computes every position itself, so the full-prefill
    reading of the same salted prompt is taken AFTER the short one. Every
    reading gets its own salt - a numbered comment before the chat template -
    so no earlier request's blocks are left in the cache, and the filling
    request carries one unit more than the cut (the cache keeps a request's
    last unit to itself). The difference is what the chunk's size alone does;
    two servers are compared reading by reading (--compare)."""
    n = len(ids)
    rows, salts, k = [], [], SALT_BASE
    for fam in range(families):
        for i in range(n - 16, n):
            salt = salt_tokens(k)
            k += 1
            sids = salt + ids
            pos = len(salt) + i
            c = (pos % 16 or 16) + 16 * fam
            cut = pos - c
            # the cache does not serve a request's last 16-token unit, so the
            # request that fills the units below the cut carries one unit more
            if cut:
                post("/v1/completions", {"model": MODEL, "prompt": sids[:cut + 16], "max_tokens": 1, "temperature": 0})
            b = post("/v1/completions", {"model": MODEL, "prompt": sids[:pos], "max_tokens": 1,
                                         "temperature": 0, "logprobs": K, "return_tokens_as_token_ids": True})
            cached = (b["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            pp = {tid(t): val(v) for t, v in (b["choices"][0]["logprobs"]["top_logprobs"][0] or {}).items()}
            f = post("/v1/completions", {"model": MODEL, "prompt": sids, "max_tokens": 1,
                                         "temperature": 0, "logprobs": 1, "prompt_logprobs": K})
            pf = {tid(t): val(v) for t, v in (f["choices"][0]["prompt_logprobs"][pos] or {}).items()}
            if not pp or not pf or ids[i] not in pp or ids[i] not in pf:
                continue
            ft, pt = max(pf, key=pf.get), max(pp, key=pp.get)
            rows.append({"i": i, "c": c, "chunk": pos - cached, "full": pf[ids[i]], "short": pp[ids[i]],
                         "full_top": ft, "short_top": pt, "full_top_lp": pf[ft], "short_top_lp": pp[pt]})
            salts.append(len(salt))
    return {"families": families, "salt_base": SALT_BASE, "salt_lengths": sorted(set(salts)), "rows": rows}


def chunk_summary(c):
    """(moved by more than 0.01, of; the largest move; argmax flips) over the chunk readings."""
    rows = c["rows"] if c else []
    moved = [x for x in rows if abs(x["short"] - x["full"]) > 0.01]
    return (len(moved), len(rows), max((abs(x["short"] - x["full"]) for x in rows), default=float("nan")),
            sum(x["full_top"] != x["short_top"] for x in rows))


def summarize(r):
    rows = r["rows"]
    if not rows:
        return "no tokens generated"
    gaps = [abs(x["gap"]) for x in rows if x["gap"] == x["gap"]]
    flips = [x for x in rows if x["flip"]]
    s = (f"{r['prompt_tokens']} prompt tokens, {len(rows)} greedy tokens in {r['seconds']} s, finish {r['finish']} | "
         f"gap: mean {sum(gaps) / len(gaps):.4f}, max {max(gaps):.4f}; "
         f"|gap| > 0.01: {sum(g > 0.01 for g in gaps)}, > 0.05: {sum(g > 0.05 for g in gaps)}, "
         f"> 0.2: {sum(g > 0.2 for g in gaps)}; argmax flips {len(flips)}")
    return s


def flips_line(r):
    out = []
    for x in r["rows"]:
        if x["flip"]:
            out.append(f"pos {x['j']}: decoded top {x['dec_top']!r} {x['dec']:.3f}, "
                       f"forced top {x['pre_top']!r} {x['pre_top_lp']:.3f} "
                       f"(chosen {x['chosen']!r} forced {x['pre']:.3f})")
    return out


def run(tag, max_tokens):
    res = {"stack": stack(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "k": K, "max_tokens": max_tokens, "prompts": {}}
    for idx, (name, messages, tools, kwargs) in enumerate(PROMPTS):
        plain = read_prompt(name, messages, tools, kwargs)
        ids = salt_tokens(SALT_BASE + 1000 + idx) + plain if DC_SALT_ROWS else plain
        r = one(name, ids, max_tokens, plain=plain)
        res["prompts"][name] = r
        print(f"== {name}: {summarize(r)}")
        for line in flips_line(r)[:6]:
            print(f"   {line}")
        print(f"   head: {r['text_head']!r}")
        c = r.get("chunk")
        if c:
            moved, total, worst, flips = chunk_summary(c)
            sizes = sorted(set(x["c"] for x in c["rows"]))
            off = [x["c"] for x in c["rows"] if x["chunk"] != x["c"]]
            print(f"   the last 16 prompt positions read by prefill chunks of {sizes[0]} to {sizes[-1]} tokens "
                  f"({total} readings, {len(off)} not of the size asked) against the full prefill: "
                  f"moved by more than 0.01 in {moved}, the largest move {worst:.4f}, argmax flips {flips}")
            moved_sizes = sorted(set(x["c"] for x in c["rows"] if abs(x["short"] - x["full"]) > 0.01))
            print(f"   the chunk sizes that moved a position: {moved_sizes}")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"dc-{tag}.json")
    with open(path, "w") as f:
        json.dump(res, f)
    print(f"== written {path}")


def compare_chunk(name, ca, cb):
    """The chunk readings of two files against each other, position and chunk size by size."""
    if not ca or not cb or not cb["rows"]:
        print(f"== {name}: no chunk reading of the same positions on both sides")
        return
    rb = {(x["i"], x["c"]): x for x in cb["rows"]}
    pairs = [(x, rb[(x["i"], x["c"])]) for x in ca["rows"] if (x["i"], x["c"]) in rb]
    if not pairs:
        print(f"== {name}: no chunk reading of the same positions on both sides")
        return
    ds = [abs(x["short"] - y["short"]) for x, y in pairs]
    df = [abs(x["full"] - y["full"]) for x, y in pairs]
    print(f"== {name}: {len(pairs)} chunk readings of the same position and size on both sides")
    print(f"   the short-chunk logprob of the actual token, a against b: mean {sum(ds) / len(ds):.4f}, max {max(ds):.4f}; "
          f"count > 0.01: {sum(v > 0.01 for v in ds)}, > 0.05: {sum(v > 0.05 for v in ds)}; "
          f"argmax disagreements {sum(x['short_top'] != y['short_top'] for x, y in pairs)}")
    print(f"   the full-prefill logprob, a against b: mean {sum(df) / len(df):.4f}, max {max(df):.4f}; "
          f"count > 0.01: {sum(v > 0.01 for v in df)}")
    worst = sorted(range(len(pairs)), key=lambda q: -ds[q])[:8]
    for q in worst:
        x, y = pairs[q]
        print(f"   pos {x['i']} chunk {x['c']:2d}: short {x['short']:.4f} / {y['short']:.4f}; "
              f"full {x['full']:.4f} / {y['full']:.4f}")


def compare(pa, pb):
    a = json.load(open(pa))
    b = json.load(open(pb))
    print(f"## a: {pa}: {a['stack']}\n## b: {pb}: {b['stack']}")
    for name in a["prompts"]:
        if name not in b["prompts"]:
            continue
        ra, rb = a["prompts"][name]["rows"], b["prompts"][name]["rows"]
        common = 0
        for x, y in zip(ra, rb):
            if x["chosen"] != y["chosen"]:
                break
            common += 1
        line = f"== {name}: generated {len(ra)} / {len(rb)}; the same greedy path for {common} positions"
        if common == 0:
            print(line + "; nothing to compare")
            continue
        dd, pp, ga, gb = [], [], [], []
        for x, y in zip(ra[:common], rb[:common]):
            dd.append(abs(x["dec"] - y["dec"]))
            pp.append(abs(x["pre"] - y["pre"]) if (x["pre"] is not None and y["pre"] is not None) else float("nan"))
            ga.append(abs(x["gap"]))
            gb.append(abs(y["gap"]))
        pp = [v for v in pp if v == v]
        mean = lambda v: (sum(v) / len(v)) if v else float("nan")
        print(line)
        print(f"   decode-mode logprob of the chosen token, a against b: mean {mean(dd):.4f}, max {max(dd):.4f}; "
              f"count > 0.01: {sum(v > 0.01 for v in dd)}, > 0.05: {sum(v > 0.05 for v in dd)}")
        print(f"   prefill-mode (teacher-forced), a against b: mean {mean(pp):.4f}, max {max(pp):.4f}; "
              f"count > 0.01: {sum(v > 0.01 for v in pp)}")
        print(f"   each one's own decode-vs-prefill gap: a mean {mean(ga):.4f}, max {max(ga):.4f}; "
              f"b mean {mean(gb):.4f}, max {max(gb):.4f}")
        worst = sorted(range(common), key=lambda i: -dd[i])[:5]
        for i in worst:
            x, y = ra[i], rb[i]
            print(f"   pos {i}: decoded {x['dec']:.4f} / {y['dec']:.4f}; forced "
                  f"{(x['pre'] if x['pre'] is not None else float('nan')):.4f} / "
                  f"{(y['pre'] if y['pre'] is not None else float('nan')):.4f}")
        compare_chunk(name, a["prompts"][name].get("chunk"), b["prompts"][name].get("chunk"))


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--compare":
        if len(sys.argv) != 4:
            sys.exit(__doc__)
        compare(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        sys.exit(__doc__)
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 150)


if __name__ == "__main__":
    main()
