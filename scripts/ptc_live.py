#!/usr/bin/env python3
"""ptc_live.py <tag> [--big] - the prefix tokenization cache on the SERVING
container, over HTTP (the CT's own python; the key stays in ab_batt's helper).

The conversations of ptc_shapes.py - the same the side-container gate
ptc_gate.py checks id by id - go through /v1/chat/completions, every prefix
that a request can end with, turn by turn as an agent sends them; then once
more: every turn but each conversation's first is then a hit (the first is served
in full again - the later turns replaced what it had left). What is read:
  - the cache's counters at /metrics (hits, misses, self-checks, failures,
    evictions, tokens reused; they are made at the first hit or miss): a miss
    per conversation and pass, a hit per other turn, no failure; the cache's self-check
    is the byte-for-byte comparison with the full tokenization, made in the
    API process;
  - prompt_tokens of every answer against the token count of the same prefix
    made outside of the server (live-ref.json, written by ptc_gate.py) for the
    reference prompts;
  - through the model: /tokenize of the reference texts must give the ids
    made outside of the server, list for list; and /v1/completions with the
    rendered text (through the cache) and with those ids, both on the engine's
    cached path, must give the same first token and the same top-5 logprobs.
    The text's first request (a cold prefill when the text is new to the
    server) against the cached path is printed as information: a difference
    there is the engine's, not the cache's (scripts/ptc_model_check.py).
Lines start with PL |. Exit status 0 when all of it holds.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
sys.path.insert(0, "/root/qwen38fn/runs/nd/ptc-gate")
import ab_batt  # noqa: E402
import ptc_shapes  # noqa: E402

COUNTERS = ("hits", "misses", "tokens_reused", "selfchecks", "selfcheck_failures", "evictions")


def counters():
    req = urllib.request.Request(ab_batt.BASE + "/metrics", headers=ab_batt.hdr())
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    out = {}
    for name in COUNTERS:
        m = re.search("^vllm:prefix_tokenize_cache_" + name + r"_total(?:\{[^}]*\})? ([0-9.eE+]+)$", text, re.M)
        out[name] = None if m is None else int(float(m.group(1)))
    return out


def post(path, body, timeout=1800):
    req = urllib.request.Request(ab_batt.BASE + path, data=json.dumps(body).encode("utf-8"), headers=ab_batt.hdr())
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")), time.time() - t0, None
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, f"HTTP {e.code}: {e.read()[:300]!r}"


def say(s):
    print(f"PL | {s}", flush=True)


def wire(msgs):
    """The messages as the API takes them: on the wire a tool call's arguments
    are a JSON string (the server hands the template the parsed object, which
    is what the side-container gate gives it directly)."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"]))) for c in m["tool_calls"]]
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--big", action="store_true", help="also the last three prompts of the million-token conversation")
    ap.add_argument("--long-tail", type=int, default=3, help="how many prompts of the million-token conversation")
    ap.add_argument("--ref", default="/root/qwen38fn/runs/nd/ptc-gate/live-ref.json")
    ap.add_argument("--seed", type=int, default=5, help="another seed makes every conversation new to the server")
    args = ap.parse_args()
    out = {"tag": args.tag, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # the counters are made at the cache's first hit or miss, so on a fresh
    # boot there are none yet; they must be there once the first pass is done
    before = {k: (v or 0) for k, v in counters().items()}
    say(f"counters before: {before}")

    shapes = ptc_shapes.build_shapes(ptc_shapes.Text(args.seed), big=True)
    plan = []  # (name, messages prefix, kwargs)
    for name, msgs, kw in shapes:
        e = ptc_shapes.ends(msgs)
        if name == "1M":
            if not args.big:
                continue
            e = e[-args.long_tail:]
        for k in e:
            plan.append((name, msgs[:k], kw))
    say(f"{len(plan)} chat requests in {len({n for n, _, _ in plan})} conversations; pass 1: every prompt once")

    fails = 0
    per_shape: dict[str, list] = {}
    slowest = (0, "")
    tokens_ref = {}
    for pas in (1, 2):
        t_pass = time.time()
        c0 = counters()
        n_req = n_tok = 0
        for name, msgs, kw in plan:
            body = {"model": ab_batt.MODEL, "messages": wire(msgs), "max_tokens": 1, "temperature": 0,
                    "chat_template_kwargs": {k: v for k, v in kw.items() if k != "tools"}}
            if "tools" in kw:
                body["tools"] = kw["tools"]
            ans, dt, err = post("/v1/chat/completions", body)
            if err is not None:
                say(f"FAIL {name}: {err}")
                fails += 1
                continue
            n_req += 1
            usage = ans.get("usage") or {}
            n_tok += usage.get("prompt_tokens") or 0
            row = per_shape.setdefault(name, {"requests": 0, "last_tokens": 0})
            row["requests"] += 1
            row["last_tokens"] = usage.get("prompt_tokens")
            if dt > slowest[0]:
                slowest = (dt, f"{name} {usage.get('prompt_tokens')} tokens")
        c1 = {k: (v or 0) for k, v in counters().items()}
        d = {k: c1[k] - c0[k] for k in COUNTERS}
        out[f"pass{pas}"] = {"requests": n_req, "seconds": round(time.time() - t_pass, 1), **d}
        say(f"pass {pas}: {n_req} requests, {n_tok} prompt tokens, {time.time() - t_pass:.0f} s; cache: hits {d['hits']}, misses {d['misses']}, "
            f"self-checks {d['selfchecks']} ({d['selfcheck_failures']} failed), evictions {d['evictions']}, tokens reused {d['tokens_reused']}; "
            f"the slowest request {slowest[0]:.1f} s ({slowest[1]})")
    after = counters()
    missing = [k for k, v in after.items() if v is None]
    if missing:
        say(f"FAIL: no cache counters at /metrics after {len(plan)} requests ({', '.join(missing)}): the cache is not on, or not exposed")
        print("PTC LIVE FAIL")
        return 1
    total = {k: after[k] - before[k] for k in COUNTERS}
    out["total"] = total
    for name, row in per_shape.items():
        say(f"{name}: {row['requests']} requests; the last prompt {row['last_tokens']} tokens")

    convs = len({n for n, _, _ in plan})
    # one miss per conversation and pass: a pass starts again at the
    # conversation's first prompt, and its later turns have replaced what
    # that prompt left (one group per conversation, its last boundaries)
    expect_misses = convs * 2
    expect_hits = len(plan) * 2 - expect_misses
    if total["misses"] != expect_misses:
        say(f"FAIL: {total['misses']} misses, {expect_misses} expected (one per conversation and pass)")
        fails += 1
    if total["hits"] < expect_hits - 2 or total["hits"] > expect_hits + 40:
        say(f"FAIL: {total['hits']} hits, about {expect_hits} expected")
        fails += 1
    if total["selfcheck_failures"] != 0:
        say(f"FAIL: {total['selfcheck_failures']} self-checks failed")
        fails += 1
    # the self-checks are counted over the boot: the first 400 hits of it check
    # themselves, whoever sent them
    if after["selfchecks"] < min(after["hits"], 400):
        say(f"FAIL: {after['selfchecks']} self-checks for {after['hits']} hits since the boot (the first 400 hits must check themselves)")
        fails += 1
    say(f"counters: {total}")

    # the reference prompts against the server, three ways. (The check's
    # first form compared the text's cold prefill with the ids' cached one and
    # failed once in five: a cold prefill and a cached one are not the same
    # computation - the engine resumes a cached prompt from the state at the
    # last block boundary - so 3 of 11 prompts differed by up to 0.23 in the
    # top-5, the first token the same; scripts/ptc_model_check.py, 2026-12-06.)
    try:
        with open(args.ref, encoding="utf-8") as f:
            ref = json.load(f)
    except (OSError, ValueError) as e:
        say(f"WARNING: no reference file {args.ref} ({e!r}): the model check is skipped")
        ref = {}
    for name, r in ref.items():
        if name == "1M" and not args.big:
            continue
        text, ids = r["text"], r["ids"]
        # 1. the ids of the text as the server tokenizes it, list for list
        c0 = {k: (v or 0) for k, v in counters().items()}
        d, dt_tok, err = post("/tokenize", {"model": ab_batt.MODEL, "prompt": text})
        if err:
            say(f"FAIL the ids {name}: {err}")
            fails += 1
            continue
        got = d["tokens"]
        how = "a cache hit" if (counters()["hits"] or 0) > c0["hits"] else "a miss"
        equal = got == ids
        where = next((i for i, (x, y) in enumerate(zip(got, ids)) if x != y), None)
        say(f"the ids, {name} ({len(ids)} tokens; {how}): {'equal to the ids made outside, list for list' if equal else f'THEY DIFFER (first at {where})'}")
        # 2. through the model, both on the engine's cached path: the text
        #    (a hit of the cache by now) against the ids made outside
        body = {"model": ab_batt.MODEL, "prompt": text, "max_tokens": 1, "temperature": 0, "logprobs": 5}
        a, dt_a, err_a = post("/v1/completions", body)
        b, dt_b, err_b = post("/v1/completions", {**body, "prompt": ids})
        c, dt_c, err_c = post("/v1/completions", body)
        if err_a or err_b or err_c:
            say(f"FAIL through the model {name}: {err_a or ''} {err_b or ''} {err_c or ''}")
            fails += 1
            continue
        ca, cb, cc = a["choices"][0], b["choices"][0], c["choices"][0]
        lc, lb = cc["logprobs"]["top_logprobs"][0], cb["logprobs"]["top_logprobs"][0]
        same = cc["text"] == cb["text"] and lc.keys() == lb.keys()
        worst = max(abs(lc[k] - lb[k]) for k in lc.keys() & lb.keys()) if lc.keys() & lb.keys() else float("inf")
        say(f"through the model, {name} ({len(ids)} tokens; the text against the ids, both on the engine's cached path, "
            f"{dt_c:.1f} s and {dt_b:.1f} s): prompt_tokens {c['usage']['prompt_tokens']} vs {b['usage']['prompt_tokens']}; "
            f"the first token {cc['text']!r} vs {cb['text']!r}; the top-5 logprobs {'identical' if same and not worst else f'differ by at most {worst:.2e}'}")
        ok = equal and c["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"] == len(ids) and same and worst <= 1e-3
        # 3. information, not a gate: the text's first request (a cold prefill
        #    when the text was new to the server) against the cached path
        la = ca["logprobs"]["top_logprobs"][0]
        cold_diff = max(abs(la[k] - lb[k]) for k in la.keys() & lb.keys())
        say(f"   the engine, cold against cached ({dt_a:.1f} s against {dt_b:.1f} s): the first token {ca['text']!r} vs {cb['text']!r}; "
            f"the top-5 logprobs {'identical' if cold_diff == 0 and la.keys() == lb.keys() else f'differ by at most {cold_diff:.2e}'}")
        if not ok:
            say(f"FAIL through the model {name}")
            fails += 1
        out.setdefault("model", {})[name] = {"tokens": len(ids), "ids_equal": equal, "ids_how": how, "same": same, "worst": worst,
                                             "cold_vs_cached": cold_diff}

    out["fails"] = fails
    json.dump(out, open(f"/root/qwen38fn/runs/nd/logs/ptc-live-{args.tag}.json", "w"))
    say(f"wrote runs/nd/logs/ptc-live-{args.tag}.json")
    print("PTC LIVE", "PASS" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
