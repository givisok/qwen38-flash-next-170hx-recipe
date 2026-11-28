#!/usr/bin/env python3
"""Side-by-side comparison of two ab_batt.py arms (runs on the laptop).

usage: python3 -I ab_compare.py <base.json> <test.json>
"""
import json
import statistics
import sys


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def pct(a, b):
    """Relative change b vs a, in % (negative = test is smaller/faster)."""
    if not a or b is None:
        return "   -  "
    return f"{100 * (b - a) / a:+6.1f}%"


def new_tok(r):
    return r["prompt_tokens"] - (r.get("cached_tokens") or 0) if r.get("prompt_tokens") is not None else None


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fit(points):
    """Least squares ttft = a + b * new_tokens. points = [(new_tokens, ttft)]."""
    n = len(points)
    if n < 3:
        return None
    sx = sum(p[0] for p in points) / n
    sy = sum(p[1] for p in points) / n
    sxx = sum((p[0] - sx) ** 2 for p in points)
    sxy = sum((p[0] - sx) * (p[1] - sy) for p in points)
    b = sxy / sxx if sxx else 0
    a = sy - b * sx
    resid = [p[1] - (a + b * p[0]) for p in points]
    rms = (sum(r * r for r in resid) / n) ** 0.5
    return a, b, rms, n


def grown(rs):
    """Measured grown-tail records; drops exact-prompt cache hits (new < 500)."""
    return [r for r in rs if r["rep"] >= 0 and r["ttft"] and r["kind"] == "grown" and (new_tok(r) or 0) >= 500]


def ladder(B, T):
    print("\n== LADDER: grown-tail TTFT on one cached prefix (medians over measured reps) ==")
    print(" tail~ |  new tok | TTFT base   test     |  min base   test   | d(med)   | tok/s base  test | reps")
    recs_b, recs_t = B.get("ladder", []), T.get("ladder", [])
    ns = sorted({r["n"] for r in recs_b} | {r["n"] for r in recs_t})
    for n in ns:
        if n == 0:
            rb = [r for r in recs_b if r["n"] == 0 and r["rep"] >= 0 and r["ttft"]]
            rt = [r for r in recs_t if r["n"] == 0 and r["rep"] >= 0 and r["ttft"]]
        else:
            rb, rt = grown([r for r in recs_b if r["n"] == n]), grown([r for r in recs_t if r["n"] == n])
        if not rb or not rt:
            continue
        mb, mt = med([r["ttft"] for r in rb]), med([r["ttft"] for r in rt])
        nb, nt = med([new_tok(r) for r in rb]), med([new_tok(r) for r in rt])
        kind = "resend" if n == 0 else "grown"
        rate = ""
        if kind == "grown" and nb and nt:
            rate = f"{nb / mb:8.0f} {nt / mt:8.0f}"
        print(
            f" {n:5d} | {nb:4.0f}/{nt:<4.0f} | {mb:7.3f} {mt:7.3f}    | {min(r['ttft'] for r in rb):7.3f} "
            f"{min(r['ttft'] for r in rt):7.3f} | {pct(mb, mt)} | {rate} | {len(rb)}/{len(rt)} ({kind})"
        )
    for name, R in (("base", B), ("test", T)):
        f = fit([(new_tok(r), r["ttft"]) for r in grown(R.get("ladder", []))])
        if f:
            print(f"  fit {name}: ttft = {f[0]:.3f}s + {1000 * f[1]:.3f} ms/token  (rms {f[2] * 1000:.0f} ms, n={f[3]})")


def conc(B, T):
    print("\n== CONC: parallel agent turns (N requests, ~4k tail each) ==")
    print(" N | all-served (max TTFT) med: base   test  | agg tok/s med: base  test | per-request TTFT base / test (all reps)")
    for n in sorted({r["n"] for r in B.get("conc", []) if r.get("section") == "conc"} |
                    {r["n"] for r in T.get("conc", []) if r.get("section") == "conc"}):
        row = {}
        for name, R in (("b", B), ("t", T)):
            rs = [r for r in R.get("conc", []) if r.get("section") == "conc" and r["n"] == n and r["ttft"]]
            by = {}
            for r in rs:
                by.setdefault(r["rep"], []).append(r)
            alls = [max(x["ttft"] for x in rr) for rr in by.values()]
            aggs = [sum(new_tok(x) or 0 for x in rr) / max(x["total"] for x in rr) for rr in by.values()]
            row[name] = (med(alls), med(aggs), sorted(r["ttft"] for r in rs))
        print(
            f" {n} | {row['b'][0]:.3f} {row['t'][0]:.3f} ({pct(row['b'][0], row['t'][0])}) | "
            f"{row['b'][1]:6.0f} {row['t'][1]:6.0f} ({pct(row['b'][1], row['t'][1])}) | "
            f"{['%.2f' % x for x in row['b'][2]]} / {['%.2f' % x for x in row['t'][2]]}"
        )


def cold(B, T):
    print("\n== COLD prefill (fresh prompt; tok/s = new tokens / TTFT) ==")
    print("  size | TTFT base | TTFT test | tok/s base (each) | tok/s test (each) | d(median)")
    rb, rt = B.get("cold", []), T.get("cold", [])
    for n in sorted({r["n"] for r in rb} | {r["n"] for r in rt}):
        b = [r for r in rb if r["n"] == n and r["ttft"]]
        t = [r for r in rt if r["n"] == n and r["ttft"]]
        if not b or not t:
            continue
        rb_rates = [new_tok(r) / r["ttft"] for r in b]
        rt_rates = [new_tok(r) / r["ttft"] for r in t]
        print(
            f" {n:6d} | {['%.2f' % r['ttft'] for r in b]} | {['%.2f' % r['ttft'] for r in t]} | "
            f"{['%.0f' % x for x in rb_rates]} | {['%.0f' % x for x in rt_rates]} | {pct(med(rb_rates), med(rt_rates))}"
        )


def contention(B, T):
    print("\n== CONTENTION: decode A + late cold prefill B ==")
    keys = ("a_completion_tokens", "a_total", "a_events_during_b_prefill", "a_max_gap",
            "a_stalls_over_1s", "b_new_tokens", "b_ttft")
    for k in keys:
        print(f"  {k:26s} base={B.get('contention', {}).get(k)}  test={T.get('contention', {}).get(k)}")


def logprob(B, T):
    """rows = [pos, actual_id, logprob(actual), top1_id, logprob(top1)]"""
    print("\n== LOGPROB gate: teacher-forced prompt logprobs, same text in both arms ==")
    for n in sorted(set(B.get("logprob", {})) & set(T.get("logprob", {}))):
        rb, rt = B["logprob"][n]["rows"], T["logprob"][n]["rows"]
        if len(rb) != len(rt) or any(x[0] != y[0] or x[1] != y[1] for x, y in zip(rb, rt)):
            print(f"  ~{n}: rows differ in length or actual tokens ({len(rb)} vs {len(rt)}) - not comparable")
            continue
        both = [(x, y) for x, y in zip(rb, rt) if x[2] is not None and y[2] is not None]
        d = sorted(abs(x[2] - y[2]) for x, y in both)
        flips = sum(1 for x, y in zip(rb, rt) if x[3] != y[3])
        mb = statistics.mean(x[2] for x, _ in both)
        mt = statistics.mean(y[2] for _, y in both)
        q = lambda p: d[min(len(d) - 1, int(p * len(d)))] if d else 0
        print(
            f"  ~{n}: positions={len(rb)} | mean logprob(actual) {mb:.4f} -> {mt:.4f} | "
            f"|dlogprob| mean={statistics.mean(d):.5f} p50={q(0.5):.5f} p99={q(0.99):.4f} max={max(d):.4f} | "
            f">0.1: {sum(1 for x in d if x > 0.1)}  >1.0: {sum(1 for x in d if x > 1.0)} | top-1 flips={flips}"
        )
    for R, name in ((B, "base"), (T, "test")):
        for e in R.get("logprob_errors", []):
            print(f"  {name}: logprob ~{e['n']} failed: HTTP {e['code']}: {e['msg'][:160]}")
    for R, name in ((B, "base"), (T, "test")):
        for e in R.get("section_errors", []):
            print(f"  {name}: section {e['section']} ERROR {e['error']}")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    B, T = load(sys.argv[1]), load(sys.argv[2])
    print(
        f"base = {B['tag']} (yml max-num-batched-tokens={B.get('yml_max_num_batched_tokens')}, "
        f"{B['started']}, wall {B.get('wall_seconds', 0):.0f}s)   "
        f"test = {T['tag']} (yml max-num-batched-tokens={T.get('yml_max_num_batched_tokens')}, "
        f"{T['started']}, wall {T.get('wall_seconds', 0):.0f}s)"
    )
    print(f"prefix prompt tokens (/tokenize): base={B.get('prefix_prompt_tokens')} test={T.get('prefix_prompt_tokens')}")
    ladder(B, T)
    conc(B, T)
    cold(B, T)
    contention(B, T)
    logprob(B, T)


if __name__ == "__main__":
    main()
