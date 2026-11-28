#!/usr/bin/env python3
"""max-num-batched-tokens A/B battery - one arm per run (stdlib only).

usage: python3 ab_batt.py <tag> [--sections ladder,conc,cold,logprob,contention]
                         [--reps 5] [--smoke] [--yml /path/to/stack.yml]

Every prompt is seeded by (section, size, index, rep) only - never by the arm
or by the clock - so both arms send byte-identical requests. Only the cold
prompts carry a unique nonce. Token counts come from usage, never from
estimates. Raw records: /root/qwen38fn/runs/mnbt-ab/<tag>.json
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8080"
MODEL = "qwen3.8"
OUT_DIR = "/root/qwen38fn/runs/mnbt-ab"
RU_BLOCK_PATH = "/root/qwen38fn/tools/ru_block.txt"
KEY_YML = "/root/qwen38fn/configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml"
OK_TAIL = "\n\nReply with the single word OK."

LADDER = [250, 1728, 3456, 5184, 6912, 8192, 10368, 13824, 20736]


def api_key():
    m = re.search(r"^api-key:\s*(\S+)", open(KEY_YML, encoding="utf-8").read(), re.M)
    if not m:
        raise SystemExit("api key not found in the prod yml")
    return m.group(1)


_KEY = None


def hdr(sse=False):
    """Auth headers; the key is read on first use and never printed."""
    global _KEY
    if _KEY is None:
        _KEY = api_key()
    h = {"Content-Type": "application/json", "Authorization": "Bearer " + _KEY}
    if sse:
        h["Accept"] = "text/event-stream"
    return h


# ----------------------------------------------------------------- transport
def get(path, timeout=120):
    with urllib.request.urlopen(
        urllib.request.Request(BASE + path, headers=hdr()), timeout=timeout
    ) as r:
        return r.read()


def post(path, body, timeout=3600):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode("utf-8"), headers=hdr()
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tokenize_ids(text):
    body = {"model": MODEL, "prompt": text, "add_special_tokens": False}
    req = urllib.request.Request(
        BASE + "/tokenize", data=json.dumps(body).encode("utf-8"), headers=hdr()
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))["tokens"]


def n_tokens(text):
    return len(tokenize_ids(text))


def chat_stream(content, max_tokens=2, thinking=False, temperature=0, timeout=3600):
    """One streamed chat completion -> timings + usage.

    ttft = time to the first non-empty delta (content or reasoning).
    `events` holds the absolute arrival time of every delta.
    """
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=hdr(sse=True),
    )
    t0 = time.time()
    t_hdr = ttft = t_last = None
    usage, parts, ev, finish = {}, [], [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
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
            txt = (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
                or ""
            )
            if txt:
                now = time.time()
                ev.append(now)
                if ttft is None:
                    ttft = now
                t_last = now
                parts.append(txt)
    t_end = time.time()
    det = usage.get("prompt_tokens_details") or {}
    return {
        "t0": t0,
        "t_hdr": (t_hdr - t0) if t_hdr else None,
        "ttft": (ttft - t0) if ttft else None,
        "total": t_end - t0,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": det.get("cached_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens"),
        "finish": finish,
        "n_events": len(ev),
        "text": "".join(parts),
        "events": ev,
    }


def new_tokens(r):
    if r.get("prompt_tokens") is None:
        return None
    return r["prompt_tokens"] - (r.get("cached_tokens") or 0)


def running_counts():
    txt = get("/metrics").decode("utf-8", "replace")

    def val(name):
        s = 0.0
        for line in txt.splitlines():
            if line.startswith(name + "{") or line.startswith(name + " "):
                s += float(line.rsplit(" ", 1)[1])
        return s

    return val("vllm:num_requests_running"), val("vllm:num_requests_waiting")


def wait_quiet(need=3, cap=600):
    """True once no request is running/waiting for `need` polls in a row."""
    ok, t0 = 0, time.time()
    while time.time() - t0 < cap:
        r, w = running_counts()
        if r == 0 and w == 0:
            ok += 1
            if ok >= need:
                return True
        else:
            ok = 0
            print(f"  [quiet] busy: running={r:.0f} waiting={w:.0f}", flush=True)
        time.sleep(2)
    return False


# -------------------------------------------------------------------- text
WORDS = (
    "the server handled request queue memory buffer cache index query thread "
    "worker process module service cluster packet frame socket token stream "
    "record entry table column row value field schema index cursor batch task "
    "signal channel event handler callback promise future logger trace metric "
    "alert threshold window sample profile benchmark latency throughput limit "
    "quota budget account session ticket grant scope policy role tenant domain "
    "region zone node replica shard partition ledger balance invoice payment "
    "refund order shipment carrier route depot warehouse inventory stock label "
    "package parcel container manifest driver vehicle fuel mileage highway "
    "bridge tunnel station platform schedule delay arrival departure passenger "
    "crew captain engineer officer pilot guard farmer baker miller carpenter "
    "mason plumber painter tailor cobbler weaver dyer smith miner sailor "
    "merchant trader banker lawyer doctor teacher student writer singer dancer "
    "actor painter chef waiter porter cleaner gardener keeper watcher runner "
    "walker swimmer climber rider hunter fisher sampler planner builder maker "
    "fixer tester checker reader writer editor reviewer approver auditor "
    "owner manager leader director partner investor founder donor guest host "
    "user admin operator maintainer supporter helper adviser assistant deputy "
    "senior junior principal staff chief head head assistant"
).split()
NAMES = (
    "parse merge split join filter sort group reduce map fold scan chunk batch "
    "validate normalize encode decode transform convert collect gather scatter "
    "dispatch schedule resolve expand compact index lookup cache store load "
    "save fetch push pull peek pop shift rotate swap clamp round floor ceil "
    "trace debug check verify audit count sum avg min max"
).split()


def gen_text(target_tokens, seed):
    """Seeded prose/log/code mix, roughly 4 chars per token."""
    rng = random.Random(str(seed))
    out, n = [], 0
    limit = int(target_tokens * 4.0)
    while n < limit:
        u = rng.random()
        if u < 0.55:
            k = rng.randrange(7, 22)
            s = " ".join(rng.choice(WORDS) for _ in range(k)).capitalize() + ". "
        elif u < 0.80:
            s = "2026-11-%02dT%02d:%02d:%02dZ [%s] worker-%d handled job %d in %.3fs status=%s\n" % (
                rng.randrange(10, 28),
                rng.randrange(0, 24),
                rng.randrange(0, 60),
                rng.randrange(0, 60),
                rng.choice(("INFO", "WARN", "DEBUG", "ERROR")),
                rng.randrange(100),
                rng.randrange(10**6),
                rng.random() * 4,
                rng.choice(("ok", "ok", "ok", "retry", "drop")),
            )
        else:
            s = "def %s_%d(x, y=%d):\n    return x * %d + y\n\n" % (
                rng.choice(NAMES),
                rng.randrange(99),
                rng.randrange(100),
                rng.randrange(1, 999),
            )
        out.append(s)
        n += len(s)
    return "".join(out)


def filler(target_tokens, nonce):
    """The journal's inventory-record filler (cold-prefill probes)."""
    para = (
        "Record {n}: the quarterly inventory of subsystem {m} lists {n} widgets, "
        "{n7} connectors, and {n3} fasteners, stored in aisle {m} bin {n7}. "
        "The auditor signed page {n3} on day {n} of month {m}. Ref {nonce}."
    )
    est = target_tokens * 4
    out, total, idx = [], 0, 0
    while total < est:
        n = idx % 977 + 3
        m = idx % 41 + 1
        n7 = (idx * 7) % 997 + 5
        n3 = (idx * 3) % 331 + 2
        s = para.format(n=n, m=m, n7=n7, n3=n3, nonce=nonce)
        out.append(s)
        total += len(s)
        idx += 1
    return " ".join(out)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f3(x):
    return f"{x:.3f}" if x is not None else "  -  "


def fmt_req(r):
    return (
        f"ttft={f3(r['ttft'])}s hdr={f3(r['t_hdr'])}s prompt={r['prompt_tokens']} "
        f"cached={r['cached_tokens']} new={new_tokens(r)} comp={r['completion_tokens']}"
    )


# ----------------------------------------------------------------- sections
def sec_ladder(res, reps, smoke):
    """Grown-tail TTFT on one cached prefix: the primary metric."""
    ladder = [250, 1728] if smoke else LADDER
    P = res["_prefix_text"]
    recs = []
    for rep in range(-1, reps):  # rep -1 = warm-up pass (JIT), kept but flagged
        for n in ladder:
            seed = f"ladder-{n}-w" if rep < 0 else f"ladder-{n}-{rep}"
            r = chat_stream(P + "\n\n" + gen_text(n, seed) + OK_TAIL, max_tokens=2)
            r.update(section="ladder", n=n, rep=rep, kind="grown")
            recs.append(r)
            print(f"  [ladder] rep{rep:+d} tail~{n:6d}: {fmt_req(r)}", flush=True)
        # identical resend of measured rep 0's ladder[1] prompt: once rep 0 has
        # run, everything is cached and this is the pure turnaround floor
        r = chat_stream(P + "\n\n" + gen_text(ladder[1], f"ladder-{ladder[1]}-0") + OK_TAIL, max_tokens=2)
        r.update(section="ladder", n=0, rep=rep, kind="resend")
        recs.append(r)
        print(f"  [ladder] rep{rep:+d} resend      : {fmt_req(r)}", flush=True)
    res["ladder"] = recs

    print("\n  LADDER SUMMARY (measured reps only):")
    print("  tail~ | new tok | TTFT med  min    max   | prefill tok/s (new/med)")
    for n in ladder + [0]:
        rs = [r for r in recs if r["n"] == n and r["rep"] >= 0 and r["ttft"]]
        if not rs:
            continue
        ts = [r["ttft"] for r in rs]
        nt = med([new_tokens(r) for r in rs])
        kind = "resend" if n == 0 else "grown"
        rate = (nt / med(ts)) if (nt and kind == "grown") else 0
        print(
            f"  {n:5d} | {nt:7.0f} | {med(ts):6.3f} {min(ts):6.3f} {max(ts):6.3f} "
            f"| {rate:7.0f}  ({kind}, {len(rs)} reps)"
        )


def sec_conc(res, reps, smoke):
    """Parallel agent turns: N distinct cached prefixes, each grown by a tail."""
    levels = [2] if smoke else [4, 8]
    tail_n = 1500 if smoke else 4096
    pfx_n = 6000 if smoke else 20000
    reps = 1 if smoke else reps
    prefixes = [filler(pfx_n, f"conc-Q{k}") for k in range(max(levels))]
    recs = []
    for k, q in enumerate(prefixes):
        r = chat_stream(q + OK_TAIL, max_tokens=2)
        r.update(section="conc_warm", k=k)
        recs.append(r)
        print(f"  [conc] warm prefix {k}: {fmt_req(r)}", flush=True)
    time.sleep(3)
    for n in levels:
        for rep in range(reps):
            def one(k):
                tail = gen_text(tail_n, f"conc-{n}-{k}-{rep}")
                r = chat_stream(prefixes[k] + "\n\n" + tail + OK_TAIL, max_tokens=2)
                r.update(section="conc", n=n, rep=rep, k=k)
                return r

            t0 = time.time()
            with cf.ThreadPoolExecutor(n) as ex:
                rs = list(ex.map(one, range(n)))
            wall = time.time() - t0
            for r in rs:
                r["skew"] = r["t0"] - t0
            recs.extend(rs)
            ts = [r["ttft"] for r in rs]
            nt = sum(new_tokens(r) or 0 for r in rs)
            print(
                f"  [conc] N={n} rep{rep}: TTFT {fmt_list(ts)} | wall {wall:.2f}s | "
                f"new {nt} tok -> {nt / wall:.0f} tok/s",
                flush=True,
            )
            time.sleep(3)
    res["conc"] = recs
    print("\n  CONC SUMMARY: N | per-request TTFTs (all reps) | all-served (max TTFT) med | agg tok/s med")
    for n in levels:
        rs = [r for r in recs if r.get("section") == "conc" and r["n"] == n]
        by_rep = {}
        for r in rs:
            by_rep.setdefault(r["rep"], []).append(r)
        alls, aggs = [], []
        for rep, rr in by_rep.items():
            alls.append(max(x["ttft"] for x in rr))
            nt = sum(new_tokens(x) or 0 for x in rr)
            aggs.append(nt / max(x["total"] for x in rr))
        print(
            f"  {n} | {fmt_list([r['ttft'] for r in rs])} | {med(alls):.3f}s | {med(aggs):.0f}"
        )


def fmt_list(xs):
    return "[" + ", ".join(f"{x:.2f}" for x in xs) + "]"


def sec_cold(res, smoke):
    plan = [(4000, 2)] if smoke else [(8000, 3), (32000, 3), (120000, 3), (256000, 1)]
    recs = []
    for n, k in plan:
        for i in range(k):
            nonce = f"cold{n}-{i}-{time.time_ns()}"
            text = f"[ref {nonce}] " + filler(n, nonce) + "\n\nSummarize the records above in one sentence."
            r = chat_stream(text, max_tokens=8)
            r.update(section="cold", n=n, i=i)
            recs.append(r)
            nt = new_tokens(r)
            rate = (nt / r["ttft"]) if (nt and r["ttft"]) else 0
            print(
                f"  [cold] ~{n:6d} #{i}: {fmt_req(r)} -> {rate:.0f} tok/s",
                flush=True,
            )
            time.sleep(2)
    res["cold"] = recs
    print("\n  COLD SUMMARY: size | TTFTs | tok/s (new/TTFT) | median")
    for n, _ in plan:
        rs = [r for r in recs if r["n"] == n and r["ttft"]]
        rates = [new_tokens(r) / r["ttft"] for r in rs]
        print(
            f"  {n:6d} | {fmt_list([r['ttft'] for r in rs])} | "
            f"{', '.join(f'{x:.0f}' for x in rates)} | {med(rates):.0f}"
        )


def sec_logprob(res, smoke):
    """Teacher-forced prompt logprobs: a numerics gate across arms."""
    sizes = [3000] if smoke else [6000, 24000]
    res.setdefault("logprob", {})
    for n in sizes:
        text = gen_text(n, f"logprob-{n}")
        body = {
            "model": MODEL,
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 1,
            "prompt_logprobs": 2,
        }
        try:
            t0 = time.time()
            d = post("/v1/completions", body, timeout=1800)
            dt = time.time() - t0
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:400]
            print(f"  [logprob] ~{n}: HTTP {e.code}: {msg}", flush=True)
            res.setdefault("logprob_errors", []).append({"n": n, "code": e.code, "msg": msg})
            continue
        ids = tokenize_ids(text)
        pl = d["choices"][0].get("prompt_logprobs") or []
        # row = [pos, actual_id, logprob(actual), top1_id, logprob(top1)]
        rows, missing = [], 0
        for pos, entry in enumerate(pl):
            if not entry or pos >= len(ids):
                continue
            act_id = ids[pos]
            best = max(entry.items(), key=lambda kv: kv[1]["logprob"])
            act = entry.get(str(act_id))
            if act is None:
                missing += 1
            rows.append([pos, act_id, act["logprob"] if act else None, int(best[0]), best[1]["logprob"]])
        usage = d.get("usage") or {}
        res["logprob"][str(n)] = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "tokenize_len": len(ids),
            "seconds": dt,
            "rows": rows,
        }
        print(
            f"  [logprob] ~{n}: prompt_tokens={usage.get('prompt_tokens')} tokenize={len(ids)} "
            f"positions={len(rows)} actual-not-returned={missing} in {dt:.2f}s",
            flush=True,
        )
        time.sleep(1)


def sec_contention(res, smoke):
    """Streaming decode A + a late cold prefill B: A's stalls and B's TTFT."""
    b_n = 30000 if smoke else 120000
    a_max = 100 if smoke else 500
    a_prompt = (
        "Напиши подробный рассказ о том, как мастер часовщик чинил старые часы "
        "в мастерской на углу улицы. Подробно, по абзацам, с деталями."
    )
    nonce = f"ct-{time.time_ns()}"
    b_text = f"[ref {nonce}] " + filler(b_n, nonce) + "\n\nSummarize the records above in one sentence."
    out = {}

    def run_a():
        out["a"] = chat_stream(a_prompt, max_tokens=a_max)

    th = threading.Thread(target=run_a)
    th.start()
    time.sleep(2.0)
    tb = time.time()
    out["b"] = chat_stream(b_text, max_tokens=8)
    th.join()
    a, b = out["a"], out["b"]
    b_win = (tb, tb + (b["ttft"] or 0))
    ev = a["events"]
    during = [t for t in ev if b_win[0] <= t <= b_win[1]]
    gaps = [ev[i + 1] - ev[i] for i in range(len(ev) - 1)]
    stalls = [g for g in gaps if g > 1.0]
    rec = {
        "a_events_total": len(ev),
        "a_events_during_b_prefill": len(during),
        "a_max_gap": max(gaps) if gaps else None,
        "a_stalls_over_1s": [round(g, 3) for g in stalls],
        "a_total": a["total"],
        "a_completion_tokens": a["completion_tokens"],
        "b_ttft": b["ttft"],
        "b_prompt_tokens": b["prompt_tokens"],
        "b_new_tokens": new_tokens(b),
    }
    res["contention"] = rec
    print(
        f"  [contention] A: {rec['a_completion_tokens']} tok in {rec['a_total']:.1f}s, "
        f"{rec['a_events_during_b_prefill']} deltas during B's prefill, max gap "
        f"{(rec['a_max_gap'] or 0):.2f}s, stalls>1s {rec['a_stalls_over_1s']} | "
        f"B: new {rec['b_new_tokens']} tok, TTFT {rec['b_ttft']:.2f}s "
        f"({(rec['b_new_tokens'] or 0) / rec['b_ttft']:.0f} tok/s)",
        flush=True,
    )


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sections", default="ladder,conc,cold,logprob,contention")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--yml", default=None, help="stack yml the server was started with")
    a = ap.parse_args()
    smoke = a.smoke
    os.makedirs(OUT_DIR, exist_ok=True)
    res = {
        "tag": a.tag,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        "smoke": smoke,
        "reps": a.reps,
    }
    if a.yml and os.path.exists(a.yml):
        txt = open(a.yml, encoding="utf-8").read()
        m = re.search(r"^max-num-batched-tokens:\s*(\d+)", txt, re.M)
        res["yml"] = a.yml
        res["yml_max_num_batched_tokens"] = int(m.group(1)) if m else None
    print(f"=== ab_batt tag={a.tag} smoke={smoke} reps={a.reps} yml_mnbt={res.get('yml_max_num_batched_tokens')}")
    quiet = wait_quiet()
    res["quiet_at_start"] = quiet
    print(f"quiet at start: {quiet} | running/waiting={running_counts()}", flush=True)

    ru = open(RU_BLOCK_PATH, encoding="utf-8").read()
    P = (ru + "\n\n") * 20 + "\n" + filler(36000, "PFX-0001")
    res["_prefix_text"] = P
    res["prefix_prompt_tokens"] = n_tokens(P)
    print(f"prefix: {len(P)} chars, {res['prefix_prompt_tokens']} tokens (/tokenize)", flush=True)

    t_all = time.time()
    for name in a.sections.split(","):
        name = name.strip()
        if not name:
            continue
        fn = {
            "ladder": lambda: sec_ladder(res, a.reps, smoke),
            "conc": lambda: sec_conc(res, a.reps, smoke),
            "cold": lambda: sec_cold(res, smoke),
            "logprob": lambda: sec_logprob(res, smoke),
            "contention": lambda: sec_contention(res, smoke),
        }.get(name)
        if fn is None:
            print(f"unknown section {name}", flush=True)
            continue
        q = wait_quiet()
        t0 = time.time()
        print(f"\n--- section {name} (quiet={q}) {time.strftime('%H:%M:%SZ', time.gmtime())} ---", flush=True)
        try:
            fn()
        except Exception as e:  # keep going: one broken section must not sink the arm
            import traceback

            traceback.print_exc()
            res.setdefault("section_errors", []).append({"section": name, "error": repr(e)[:300]})
        print(f"--- section {name} done in {time.time() - t0:.1f}s ---", flush=True)

    res["wall_seconds"] = time.time() - t_all
    res["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res.pop("_prefix_text", None)
    path = os.path.join(OUT_DIR, f"{a.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print(f"\nwrote {path} (wall {res['wall_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
