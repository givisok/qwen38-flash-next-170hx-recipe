#!/usr/bin/env python3
"""bi_probe.py - is a request's answer the same whatever runs beside it?
(HTTP only, no restart: upstream #69488's claim asked of this stack as it serves)

Upstream's #69488 says that under VLLM_BATCH_INVARIANT=1 "a Qwen3.8 request
gets the same bits alone or batched with any mix of prefills and decodes".
That switch is no lever here (on main it refuses a model with GDN layers;
under the PR it refuses speculative decoding), but the claim can be asked.
One computation is taken and given other company; every answer is compared
with its control's bit for bit.

  decode  one greedy request - the battery's first task, MAX_TOKENS tokens,
          temperature 0, the logprobs of the chosen tokens - alone (the
          control: the first ask warms the prefix cache, so every request
          compared starts decoding at once), then beside
            decoders  STREAMS sampled streams of STREAM_TOKENS tokens
            prefill   PREFILLS cold prompts of PREFILL_TOKENS tokens, still
                      prefilling when the request is sent (600,000 by
                      default: alone on this rig a 200,000-token prefill was
                      over before a 300-token request ended, 2026-12-14)
            both      the two together
          REPEATS requests for each company, then the control again. A
          request is compared by its text, its tokens and its chosen
          tokens' logprobs; at the first differing token the control's
          margin to the runner-up is printed (a thin margin is a near tie
          that flipped; a wide one is something else). On every line: what
          was open at the server when the request started and when it
          ended. A request whose company was not open at both of its ends
          is not a reading beside that company: printed, counted apart.
  split   one prompt of about SPLIT_TOKENS tokens with its prompt_logprobs,
          cold and whole (twice: the control), and then
            shared    cold and whole again while another prompt of twice
                      the length is prefilling beside it: the token budget
                      is shared, so the chunk ends fall elsewhere
            hit       the prompt's first part asked first without a salt
                      (so it is in the prefix cache), then the whole prompt
                      again: a hit. A request with prompt_logprobs reads
                      nothing from the prefix cache (on 2026-12-14
                      production answered cached 0; the engine's limit for
                      such a request is 0), so the hit is read through a
                      generation: MAX_TOKENS greedy tokens and their
                      logprobs against a cold generation's - with its own
                      control, two cold generations
          Position by position for the prompt's logprobs: how many differ,
          the first one, the top-1 flips.

The criteria, written before any number is read:
  INVARIANT       every control pair identical and every request identical
                  to its control
  NOT INVARIANT   every control pair identical and some request differs
  NO READING      a control pair differs (nothing to compare with), a
                  company gave no request beside it, or nothing could be
                  asked
Production of 2026-12-11 is known to be NOT INVARIANT beside decoders
(runs/offer54-20261211.txt: five pairs of five) - in the usual set this is
a reading to track, not a gate: a gate needs a fix first.

usage: python3 bi_probe.py <tag> [--sets decode,split] [--repeats 3]
                            [--tasks 1] [--max-tokens 300]
                            [--streams 6] [--stream-tokens 3000]
                            [--prefills 1] [--prefill-tokens 600000]
                            [--split-tokens 65536] [--company-cap 1800]
                            [--out DIR]
The exit code is 0 for a reading (INVARIANT or NOT INVARIANT), 2 for NO
READING. The last line starts with BI-PROBE.
The battery's module is taken up to its first section (nothing of the
battery runs): its key comes from the environment (QWEN38FN_API_KEY) and is
used in the Authorization header only; it is never printed. stdlib only;
nothing here touches the config, the container or the trees.
Raw: <out>/<tag>.json - the texts and the logprob vectors; no key.
Knobs for a test: BATTERY (the battery's file), STREAM_WAIT and PREFILL_WAIT
(seconds between a company's start and the request), BI_BASE (the server's
address, for a stand-in).
"""
import argparse
import io
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request

BATTERY = os.environ.get("BATTERY", "/root/qwen38fn/tools/std_battery.py")
STREAM_WAIT = float(os.environ.get("STREAM_WAIT", "6"))
PREFILL_WAIT = float(os.environ.get("PREFILL_WAIT", "2"))
OUT_DIR = "/root/qwen38fn/runs/bi-probe"
INVARIANT, NOT_INVARIANT, NO_READING = "INVARIANT", "NOT INVARIANT", "NO READING"
COMPANIES = ("decoders", "prefill", "both")
KINDS = ("streams", "prefills")


def say(s=""):
    print(s, flush=True)


def battery():
    """the battery's functions and its tasks, without running it"""
    src = open(BATTERY, encoding="utf-8").read()
    marker = 'print("=== 1. SOLO TG'
    if marker not in src:
        sys.exit(f"bi_probe: the battery's first section marker is not in {BATTERY}")
    head = src.split(marker)[0]
    ns = {}
    keep = sys.stdout
    sys.stdout = io.StringIO()   # the head prints the PLE status line: not ours
    try:
        exec(compile(head, "std_battery-head", "exec"), ns)
    finally:
        sys.stdout = keep
    if os.environ.get("BI_BASE"):   # the stand-in server of the mock test
        ns["BASE"] = os.environ["BI_BASE"]
    return ns


def tid(s):
    """token id from a 'token_id:N' key, else an int, else -1"""
    if isinstance(s, int):
        return s
    if isinstance(s, str) and s.startswith("token_id:"):
        return int(s[9:])
    try:
        return int(s)
    except ValueError:
        return -1


def lp_of(v):
    """a logprobs entry's value: {"logprob": x}, else x, else nan"""
    if isinstance(v, dict):
        return float(v["logprob"]) if v.get("logprob") is not None else math.nan
    return float(v) if isinstance(v, (int, float)) else math.nan


class InFlight:
    """what of ours is open at the server: from the moment a request is sent to its end"""

    def __init__(self):
        self.lock = threading.Lock()
        self.n = dict.fromkeys(KINDS, 0)

    def now(self):
        with self.lock:
            return dict(self.n)

    def add(self, kind, k):
        with self.lock:
            self.n[kind] += k

    @staticmethod
    def of(d):
        return f"streams {d['streams']}, prefills {d['prefills']}"


def ask_g(ns, task, max_tokens, lps=2, prompt=None, salt=None):
    """one greedy request: text, token ids, the chosen tokens' logprobs and the top-2 at each; lps: how many
    logprobs to ask for (0: none); prompt: token ids in place of the task (the split set's hit);
    salt: the prefix cache's salt (a cold request). A server that refuses logprobs says so in `refused`."""
    t0 = time.time()
    body = {"model": "qwen3.8", "prompt": task if prompt is None else prompt, "max_tokens": max_tokens, "temperature": 0}
    if lps:
        body.update(logprobs=lps, return_tokens_as_token_ids=True)
    if salt:
        body["cache_salt"] = salt
    try:
        r = ns["post"](body)
    except urllib.error.HTTPError as e:
        if lps and e.code == 400:
            return {"text": None, "err": f"HTTPError: {e.code}", "refused": True}
        return {"text": None, "err": f"{type(e).__name__}: {str(e)[:120]}"}
    except Exception as e:   # a server going away closes the connection
        return {"text": None, "err": f"{type(e).__name__}: {str(e)[:120]}"}
    ch = r["choices"][0]
    lg = ch.get("logprobs") or {}
    u = r.get("usage") or {}
    return {"text": ch["text"], "ids": list(lg.get("tokens") or []), "lps": list(lg.get("token_logprobs") or []),
            "tops": list(lg.get("top_logprobs") or []),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "tokens": u.get("prompt_tokens"),
            "seconds": time.time() - t0, "err": None}


def margin(ans, i):
    """the best against the second best of top_logprobs[i]: None when fewer than two came"""
    top = ans["tops"][i] if i < len(ans["tops"]) else None
    if not top:
        return None
    vals = sorted((lp_of(v) for v in top.values()), reverse=True)
    return vals[0] - vals[1] if len(vals) > 1 and not math.isnan(vals[1]) else None


def compare_g(ref, ans):
    """an answer against its control: the text, the tokens, the chosen tokens' logprobs"""
    ta, tb = [tid(t) for t in ref["ids"]], [tid(t) for t in ans["ids"]]
    n = min(len(ref["lps"]), len(ans["lps"]))
    idx = [i for i in range(n) if ref["lps"][i] is not None and ans["lps"][i] is not None]
    diffs = [i for i in idx if ref["lps"][i] != ans["lps"][i]]
    m = min(len(ta), len(tb))
    d = {"same_text": ref["text"] == ans["text"], "n": len(idx), "n_diff": len(diffs) + abs(len(ref["lps"]) - len(ans["lps"])),
         "first": diffs[0] if diffs else (n if len(ref["lps"]) != len(ans["lps"]) else None),
         "flips": sum(1 for i in range(m) if ta[i] != tb[i]) + abs(len(ta) - len(tb)), "margin": None}
    d["same_lps"] = d["n_diff"] == 0 if d["n"] else None   # None: the server gave no logprobs
    if d["first"] is not None and d["n"]:
        d["margin"] = margin(ref, d["first"])
    d["same"] = d["same_text"] and d["same_lps"] is not False and d["flips"] == 0
    return d


def describe_g(ref, ans, d):
    """the middle of a decode line"""
    if d["same"] and d["n"]:
        return f"{d['n']} logprobs compared"
    parts = []
    if d["same_text"]:
        parts.append("the text is the same")
    else:
        a, b = ref["text"], ans["text"]
        i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        parts.append(f"the text differs from char {i} of {len(a)} / {len(b)} bytes")
    if d["n"] == 0:
        parts.append("no logprobs came: compared by text and tokens only")
    elif d["same_lps"]:
        parts.append(f"{d['n']} logprobs the same")
    else:
        parts.append(f"logprobs differ in {d['n_diff']} of {d['n']}, first at token {d['first']}")
        if d["margin"] is not None:
            parts.append(f"the control's margin there {d['margin']:.4f}")
    if d["flips"]:
        parts.append(f"{d['flips']} tokens differ")
    return "; ".join(parts)


def beside(kind, s0, s1):
    """was the request's company open at both of its ends, and nothing else beside?"""
    own = ("streams",) if kind == "decoders" else ("prefills",) if kind == "prefill" else KINDS
    other = tuple(k for k in KINDS if k not in own)
    return all(s[k] > 0 for s in (s0, s1) for k in own) and all(s[k] == 0 for s in (s0, s1) for k in other)


def stream(ns, a, flight, k):
    """one decoder of the company: STREAM_TOKENS sampled tokens"""
    p = ns["filler"](1500, f"BI-S{k}-{time.time_ns()}") + "\n\nWrite a long story about the inventory above."
    flight.add("streams", 1)
    try:
        ns["post_stream"]({"model": "qwen3.8", "prompt": p, "max_tokens": a.stream_tokens, "temperature": 0.7,
                           "stream": True})
    except Exception as e:
        say(f"      stream {k} ended early: {type(e).__name__}: {str(e)[:120]}")
    finally:
        flight.add("streams", -1)


def prefill(ns, a, flight, k):
    """one prefill of the company: PREFILL_TOKENS cold tokens, one token out"""
    nonce = f"BI-P{k}-{time.time_ns()}"
    p = ns["filler"](a.prefill_tokens, nonce) + "\n\nSummarize the inventory records above in one sentence."
    flight.add("prefills", 1)
    try:
        ns["post"]({"model": "qwen3.8", "prompt": p, "max_tokens": 1, "temperature": 0, "cache_salt": nonce})
    except Exception as e:
        say(f"      prefill {k} ended early: {type(e).__name__}: {str(e)[:120]}")
    finally:
        flight.add("prefills", -1)


def end_company(th, kind, a):
    """wait for a company to end; say so when it does not within the cap"""
    t0 = time.time()
    for t in th:
        t.join(max(0.0, a.company_cap - (time.time() - t0)))
    if any(t.is_alive() for t in th):
        say(f"   {kind}: still open {a.company_cap} s after its start; going on")


def set_decode(ns, a, flight, res):
    out = res["decode"] = []
    for label, task in ns["TASKS"][: max(1, a.tasks)]:
        say(f"\n== decode: task {label}, {a.max_tokens} tokens, {a.repeats} requests for each company")
        t0 = time.time()
        warm = ask_g(ns, task, a.max_tokens, a.lps)
        if warm["text"] is None and warm.get("refused"):
            say(f"   the server refuses logprobs ({warm['err']}): going on by text and tokens only")
            a.lps = 0
            warm = ask_g(ns, task, a.max_tokens, a.lps)
        if warm["text"] is None:
            say(f"   nothing could be asked: {warm['err']}")
            out.append({"task": label, "error": warm["err"], "control_ok": False, "company": {}})
            continue
        ref = ask_g(ns, task, a.max_tokens, a.lps)
        second = ask_g(ns, task, a.max_tokens, a.lps)
        one = {"task": label, "control_ok": False, "company": {}}
        if ref["text"] is None or second["text"] is None:
            say(f"   control, alone: not read | {ref['err'] or 'ok'} | {second['err'] or 'ok'}")
            out.append(one)
            continue
        d = compare_g(ref, second)
        say(f"   control, alone: identical={d['same']} | " + ("" if d["same"] else describe_g(ref, second, d) + " | ")
            + f"{ref['cached']}/{second['cached']} tokens cached of the prompt")
        for kind in COMPANIES:
            th = [threading.Thread(target=stream, args=(ns, a, flight, k), daemon=True)
                  for k in range(a.streams if kind in ("decoders", "both") else 0)]
            th += [threading.Thread(target=prefill, args=(ns, a, flight, k), daemon=True)
                   for k in range(a.prefills if kind in ("prefill", "both") else 0)]
            for t in th:
                t.start()
            if kind in ("decoders", "both"):
                time.sleep(STREAM_WAIT)
            if kind in ("prefill", "both"):
                time.sleep(PREFILL_WAIT)
            t1 = time.time()
            c = dict(same=0, beside=0, not_beside=0, not_read=0)
            for i in range(a.repeats):
                s0 = flight.now()
                ans = ask_g(ns, task, a.max_tokens, a.lps)
                s1 = flight.now()
                if ans["text"] is None:
                    c["not_read"] += 1
                    say(f"   {kind}: request {i + 1} not read | {ans['err']} | in flight {InFlight.of(s0)} -> {InFlight.of(s1)}")
                    continue
                d = compare_g(ref, ans)
                b = beside(kind, s0, s1)
                if b:
                    c["beside"] += 1
                    c["same"] += d["same"]
                else:
                    c["not_beside"] += 1
                say(f"   {kind}: request {i + 1} identical={d['same']} | {describe_g(ref, ans, d)} | in flight "
                    f"{InFlight.of(s0)} -> {InFlight.of(s1)}{'' if b else ' | NOT beside: its company was not open at both ends'}")
            end_company(th, kind, a)
            say(f"   {kind}: {c['same']} of {c['beside']} identical ({c['beside']} beside, {c['not_beside']} not beside, "
                f"{c['not_read']} not read) in {time.time() - t1:.0f} s")
            one["company"][kind] = c
        again = ask_g(ns, task, a.max_tokens, a.lps)
        if again["text"] is None:
            say(f"   control, alone, after: not read | {again['err']}")
        else:
            d = compare_g(ref, again)
            say(f"   control, alone, after: identical={d['same']}" + ("" if d["same"] else f" | {describe_g(ref, again, d)}"))
            one["control_ok"] = compare_g(ref, second)["same"] and d["same"]
        out.append(one)
        say(f"== decode: task {label} in {time.time() - t0:.0f} s")


def tokenize(ns, text):
    """token ids of a text from the server's /tokenize"""
    req = urllib.request.Request(ns["BASE"] + "/tokenize",
                                 data=json.dumps({"model": "qwen3.8", "prompt": text, "add_special_tokens": False}).encode(),
                                 headers=ns["H"])
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())["tokens"]


def ask_prompt(ns, ids, salt):
    """prompt_logprobs of one prompt: the prompt tokens' logprobs, the top-1 ids, usage, seconds"""
    body = {"model": "qwen3.8", "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": 1,
            "prompt_logprobs": 1, "return_tokens_as_token_ids": True, "cache_salt": salt}
    t0 = time.time()
    d = ns["post"](body)
    ch = d["choices"][0]
    u = d.get("usage") or {}
    lp, tp = [], []
    for pos, entry in enumerate(ch.get("prompt_logprobs") or []):
        if pos >= len(ids) or not entry:
            lp.append(math.nan)
            tp.append(-1)
            continue
        own = next((lp_of(v) for k, v in entry.items() if tid(k) == ids[pos]), math.nan)
        best = max(entry.items(), key=lambda kv: 0.0 if math.isnan(lp_of(kv[1])) else lp_of(kv[1]))
        lp.append(own)
        tp.append(tid(best[0]))
    return {"lp": lp, "tp": tp, "tokens": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "seconds": time.time() - t0}


def compare_prompt(ref, ans, from_pos=0):
    """positions from from_pos on: where the prompt's logprobs differ from the control's"""
    n = min(len(ref["lp"]), len(ans["lp"]))
    idx = [i for i in range(from_pos, n) if not math.isnan(ref["lp"][i]) and not math.isnan(ans["lp"][i])]
    ds = [i for i in idx if ref["lp"][i] != ans["lp"][i]]
    flips = [i for i in idx if ref["tp"][i] != ans["tp"][i]]
    dd = [abs(ref["lp"][i] - ans["lp"][i]) for i in ds]
    return {"n": len(idx), "n_diff": len(ds), "first": ds[0] if ds else None, "max": max(dd, default=0.0),
            "mean": sum(dd) / len(dd) if dd else 0.0, "flips": len(flips), "first_flip": flips[0] if flips else None,
            "same": not ds and not flips and len(idx) > 0}


def describe_prompt(d):
    if d["same"]:
        return f"{d['n']} positions the same"
    s = f"{d['n_diff']} of {d['n']} differ, first at {d['first']}, max {d['max']:.4f}, mean {d['mean']:.4f}"
    return s + (f", flips {d['flips']} (first at {d['first_flip']})" if d["flips"] else ", no flips")


def set_split(ns, a, flight, res):
    say(f"\n== split: a prompt of about {a.split_tokens} tokens, cold and whole, then with company and from a hit")
    nonce = f"BI-{time.time_ns()}"
    head = ns["filler"](a.split_tokens // 2, f"BI-H-{nonce}")
    tail = ns["filler"](a.split_tokens - a.split_tokens // 2, f"BI-T-{nonce}") + "\n\nSummarize the inventory records above in one sentence."
    whole = head + " " + tail
    ids = tokenize(ns, whole)
    cut = len(tokenize(ns, head))      # the whole prompt's first tokens: a true prefix at the token level
    one = res["split"] = {"control_ok": False, "gen_control_ok": False, "gen_control": "not read", "shared": None, "hit": None,
                          "error": None}
    try:
        first = ask_prompt(ns, ids, f"{nonce}-1")
        second = ask_prompt(ns, ids, f"{nonce}-2")
    except Exception as e:
        one["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        say(f"   nothing could be asked: {one['error']}")
        return
    d = compare_prompt(first, second)
    say(f"   control, cold and whole: identical={d['same']} | {describe_prompt(d)} | {first['tokens']} tokens, "
        f"cached {first['cached']}/{second['cached']}, {first['seconds']:.1f} and {second['seconds']:.1f} s")
    one["control_ok"] = d["same"]

    q = ns["filler"](2 * a.split_tokens, f"BI-Q-{nonce}") + "\n\nSummarize the inventory records above in one sentence."

    def other():
        flight.add("prefills", 1)
        try:
            ns["post"]({"model": "qwen3.8", "prompt": q, "max_tokens": 1, "temperature": 0, "cache_salt": f"{nonce}-Q"})
        except Exception as e:
            say(f"      the other prefill ended early: {type(e).__name__}: {str(e)[:120]}")
        finally:
            flight.add("prefills", -1)

    th = threading.Thread(target=other, daemon=True)
    th.start()
    time.sleep(PREFILL_WAIT)
    s0 = flight.now()
    try:
        got = ask_prompt(ns, ids, f"{nonce}-S")
    except Exception as e:
        one["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        say(f"   shared: not read | {one['error']}")
    else:
        s1 = flight.now()
        d = compare_prompt(first, got)
        open_ = s0["prefills"] > 0 and s1["prefills"] > 0
        one["shared"] = dict(d, beside=open_ and d["n"] > 0)
        say(f"   shared, cold beside another prefill: identical={d['same']} | {describe_prompt(d)} | in flight "
            f"{InFlight.of(s0)} -> {InFlight.of(s1)}, cached {got['cached']}, {got['seconds']:.1f} s"
            + ("" if one["shared"]["beside"] else " | NOT beside" if open_ else " | nothing to compare"))
    end_company([th], "the other prefill", a)

    # hit: the prompt's first part asked first without a salt (so it is in the prefix cache), then the whole
    # prompt again without a salt. A request with prompt_logprobs reads nothing from the prefix cache (the
    # engine's limit for such a request is 0: on 2026-12-14 production answered cached 0, and the first form of
    # this arm could never read), so the hit is read through a generation - with its own control, two cold ones.
    g1 = ask_g(ns, None, a.max_tokens, a.lps, prompt=ids, salt=f"{nonce}-G1")
    g2 = ask_g(ns, None, a.max_tokens, a.lps, prompt=ids, salt=f"{nonce}-G2")
    if g1["text"] is None or g2["text"] is None:
        one["error"] = g1["err"] or g2["err"]
        say(f"   hit: not read | the cold generations: {one['error']}")
        return
    dc = compare_g(g1, g2)
    one["gen_control_ok"] = dc["same"]
    one["gen_control"] = "identical" if dc["same"] else "differs"
    say(f"   control of the hit, two cold generations: identical={dc['same']} | "
        + (f"{dc['n']} logprobs compared" if dc["same"] and dc["n"] else describe_g(g1, g2, dc))
        + f" | cached {g1['cached']}/{g2['cached']}")
    try:
        ns["post"]({"model": "qwen3.8", "prompt": ids[:cut], "max_tokens": 1, "temperature": 0})   # no salt: the first part goes into the cache
    except Exception as e:
        one["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        say(f"   hit: not read | the first part could not be asked: {one['error']}")
        return
    hit = ask_g(ns, None, a.max_tokens, a.lps, prompt=ids)   # no salt
    if hit["text"] is None:
        one["error"] = hit["err"]
        say(f"   hit: not read | {hit['err']}")
        return
    d = compare_g(g1, hit)
    read = (hit["cached"] or 0) > 0
    one["hit"] = dict(d, cached=hit["cached"], beside=read)
    if read:
        say(f"   hit, the first part cached: identical={d['same']} | {hit['cached']} of {hit['tokens']} tokens cached; "
            f"{describe_g(g1, hit, d)} | {hit['seconds']:.1f} s")
    else:
        say(f"   hit: not a reading | {hit['cached']} of {hit['tokens']} tokens cached: no hit came | {hit['seconds']:.1f} s")


def verdict(sets, res):
    """INVARIANT | NOT INVARIANT | NO READING, by the criteria in the docstring"""
    missing, differs = [], []

    def take(read, same, what):
        if not read:
            missing.append(what)
        elif not same:
            differs.append(what)

    for one in res.get("decode", []):
        ok = one.get("control_ok", False)
        for kind, c in one.get("company", {}).items():
            take(ok and c["beside"] > 0, c["same"] == c["beside"], f"decode beside {kind}")
        take(ok, ok, "the decode control")   # a control that is not identical is no reading, not a difference
    if "decode" in sets and not res.get("decode"):
        take(False, False, "the decode set")
    s = res.get("split")
    if "split" in sets:
        take(s is not None and s["control_ok"], s is not None and s["control_ok"], "the split control")
        gok = s is not None and s.get("gen_control_ok", False)
        take(gok, gok, "the control of the hit")   # the hit's own control: two cold generations
        if s is not None:
            r = s["shared"]
            take(s["control_ok"] and r is not None and r["beside"], r is not None and r["same"], "split shared")
            r = s["hit"]
            take(gok and r is not None and r["beside"], r is not None and r["same"], "split hit")
    return NO_READING if missing else NOT_INVARIANT if differs else INVARIANT


def short(c):
    return "no reading" if c["beside"] == 0 else f"{c['same']}/{c['beside']}"


def task_line(one):
    """the summary's piece for one task: its companies, or why there are none"""
    tail = "" if one.get("control_ok") else " | control not identical"
    if not one.get("company"):
        return f"{one['task']}: " + (f"not read ({one['error'][:80]})" if one.get("error") else "no request read") + tail
    return f"{one['task']}: " + ", ".join(f"{k} {short(c)}" for k, c in one["company"].items()) + tail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sets", default="decode,split")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tasks", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--streams", type=int, default=6)
    ap.add_argument("--stream-tokens", type=int, default=3000)
    ap.add_argument("--prefills", type=int, default=1)
    ap.add_argument("--prefill-tokens", type=int, default=600000)
    ap.add_argument("--split-tokens", type=int, default=65536)
    ap.add_argument("--company-cap", type=int, default=1800)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args(argv)
    a.lps = 2                          # the logprobs asked for; 0 when the server refuses them
    sets = [s for s in a.sets.split(",") if s]
    if not sets or any(s not in ("decode", "split") for s in sets):
        # (2026-12-14: "decode, split or both" was read on the rig as a value "both")
        ap.error("--sets: decode, split or decode,split")
    t0 = time.time()
    say(f"== bi_probe tag={a.tag} sets={','.join(sets)} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    res = {"decode": [], "split": None}
    try:
        ns = battery()
        flight = InFlight()
        if "decode" in sets:
            set_decode(ns, a, flight, res)
        if "split" in sets:
            set_split(ns, a, flight, res)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        say(f"ERR {res['error']}")
    v = verdict(sets, res) if not res.get("error") else NO_READING
    dec = "; ".join(task_line(one) for one in res["decode"]) or "not run"
    s = res["split"]
    if s is None:
        sp = "not run"
    else:
        # an arm whose control was not identical (or could not be read) has no reading, whatever its own line said
        gok = s.get("gen_control_ok", False)
        arms = ", ".join(f"{arm} " + ("no reading" if s[arm] is None or not s[arm]["beside"]
                                      or not (s["control_ok"] if arm == "shared" else gok)
                                      else "yes" if s[arm]["same"] else "no") for arm in ("shared", "hit"))
        sp = arms + ("" if s["control_ok"] else " | control not identical")
        if not gok:
            sp += " | the hit's control " + ("not read" if s.get("gen_control") == "not read" else "not identical")
    say(f"BI-PROBE {a.tag}: {v} | decode: {dec} | split: {sp} | {time.time() - t0:.0f} s")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"tag": a.tag, "seconds": time.time() - t0, "sets": sets, "args": vars(a), "verdict": v, "results": res},
              open(f"{a.out}/{a.tag}.json", "w"))
    say(f"== wrote {a.out}/{a.tag}.json")
    return 0 if v != NO_READING else 2


if __name__ == "__main__":
    sys.exit(main())
