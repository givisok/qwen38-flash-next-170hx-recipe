#!/usr/bin/env python3
"""draft_dist.py - is what a sampled request returns still the target model's
own distribution? A draft sampled at one temperature and verified as if it
were sampled at another would bend the output while every greedy gate stayed
green; this measures the output distribution from the API.

Measure: draft_dist.py <out.json> [--samples 600] [--N 16] [--tokens 12] [--smoke]
  For each of eight raw prefixes, `samples` completions of `tokens` tokens
  at temperature 1.0 with the agents' top_p 0.95 / top_k 20; the first four
  also with no truncation. The first token comes straight from the target (no draft
  meets it); every later one goes through the rejection sampler. Each later
  position is counted over the samples whose first token is the most common
  one, so the counts are the target's own marginals given that first token
  (an unbiased sampler makes them so, whatever the drafts were). Beside the
  counts: the server's own next-token probabilities (top-20 logprobs) at the
  prefix, and at the prefix followed by that first token.
Compare: draft_dist.py --compare <base.json> [<other.json> ...]
  Every other file against the base: the marginals of positions 2..T given
  the first token, a two-sample chi-square over the pooled head of each
  distribution. And every file, the base included, against the server's own
  probabilities: the first token (the control - it never meets a draft) and
  the second token given the first. Tokens are told apart by their text.
  The key comes from the environment and is used in the header only.
"""
from collections import Counter
import json
import math
import os
import sys
import threading
import time
import urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
PREFIXES = [  # raw prompts whose next token is nearly certain: the samples are counted given it
    "Paris is the capital of",
    "The chemical element with the symbol Au is",
    "2 + 2 = ",
    "The quick brown fox jumps over the lazy",
    "import os\nimport json\nimport s",
    "def add(a, b):\n    return a",
    "Столицей Франции является город",
    "Вода кипит при температуре сто градусов по",
]
MODES = {"agents": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
         "plain": {"temperature": 1.0, "top_p": 1.0, "top_k": -1}}
PLAIN_PREFIXES = 4  # the first so many prefixes, also with no truncation
HEAD = 24       # categories of a chi-square: the pooled head, the rest is one bucket
SHARE = 0.01    # a category must hold at least this share of the two samples together
EXP_SHARE = 0.02  # ... or this share of the expected distribution, in a one-sample test
MIN_EXP = 3.0     # a category must expect at least this many samples in each sample, or it is part of the rest


def post(body, timeout=300):
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chi2_sf(x, k):
    """The survival function of the chi-square distribution with k degrees of freedom."""
    if x <= 0:
        return 1.0
    a, xx = k / 2.0, x / 2.0
    lg = math.lgamma(a)
    if xx < a + 1:  # the series for P(a, x)
        term, s, ap = 1.0 / a, 1.0 / a, a
        for _ in range(2000):
            ap += 1
            term *= xx / ap
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return min(1.0, max(0.0, 1.0 - s * math.exp(-xx + a * math.log(xx) - lg)))
    # the continued fraction for Q(a, x)
    b, c, d, h = xx + 1 - a, 1e300, 1.0 / (xx + 1 - a), 1.0 / (xx + 1 - a)
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        c = b + an / c
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, max(0.0, math.exp(-xx + a * math.log(xx) - lg) * h))


def expected(ref, mode):
    """The distribution the server samples from, from its top-20 logprobs, by
    token text. Plain: the probabilities as they are (what lies beyond the
    top 20 is the rest). The agents' top_k 20 / top_p 0.95, as this server's
    kernel does it (read on production on 2026-12-09, two prefixes x 600
    samples): exactly the top 20 are kept, renormalized over them, and then
    the smallest prefix of them whose mass reaches 0.95."""
    items = sorted(((math.exp(v), t) for t, v in ref.items()), reverse=True)[:20]
    if mode == "plain":
        return {t: p for p, t in items}
    z = sum(p for p, _ in items)
    out, cum = {}, 0.0
    for p, t in items:
        out[t] = p / z
        cum += p / z
        if cum >= 0.95:
            break
    z = sum(out.values())
    return {t: p / z for t, p in out.items()}


def test(obs_list, exp_list):
    """Chi-square over the head of the distribution: the categories that hold
    at least SHARE of all the samples and, in every sample, an expected count
    of at least MIN_EXP (a cell that expects a fraction of a sample makes the
    test say DIFF on one stray token), at most HEAD of them; the rest is one
    more category. obs_list: a count dict per sample; exp_list: the expected
    shares of the first sample, or None for a two-sample test.
    Returns (chi2, df, the sizes of the samples, the categories, the pooled counts)."""
    one = exp_list[0] is not None
    pooled = {}
    for o in obs_list:
        for t, c in o.items():
            pooled[t] = pooled.get(t, 0) + c
    total = sum(pooled.values())
    share = (lambda t: exp_list[0].get(t, 0.0)) if one else (lambda t: pooled[t] / total)
    cats = [t for t, c in sorted(pooled.items(), key=lambda kv: -kv[1])
            if c >= SHARE * total and min(sum(o.values()) for o in obs_list) * share(t) >= MIN_EXP]
    if one:
        cats += [t for t, p in sorted(exp_list[0].items(), key=lambda kv: -kv[1])
                 if p >= EXP_SHARE and sum(obs_list[0].values()) * p >= MIN_EXP and t not in cats]
        cats = cats[:HEAD]
    chi2, cells = 0.0, 0
    for o, e in zip(obs_list, exp_list):
        n = sum(o.values())
        ex = {t: n * (e.get(t, 0.0) if one else pooled[t] / total) for t in cats}
        for t in cats:
            chi2 += (o.get(t, 0) - ex[t]) ** 2 / ex[t]
        rest = n * (1.0 - sum(share(t) for t in cats))
        if rest > 0:
            chi2 += (n - sum(o.get(t, 0) for t in cats) - rest) ** 2 / rest
            cells = len(cats) + 1
        else:
            cells = len(cats)
    # one sample: categories - 1; two samples over the same categories: (r - 1)(c - 1) = c - 1 as well
    df = cells - 1
    return chi2, max(df, 1), [sum(o.values()) for o in obs_list], cats, pooled


def measure(out_path, samples, n, tokens, smoke):
    if smoke:
        samples, tokens = 40, 6
    doc = {"tokens": tokens, "samples": samples, "n": n,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "modes": {}}
    ids = []
    for p in PREFIXES:
        req = urllib.request.Request(BASE + "/tokenize", data=json.dumps({"model": "qwen3.8", "prompt": p}).encode(), headers=H)
        with urllib.request.urlopen(req, timeout=60) as r:
            ids.append(json.loads(r.read().decode())["tokens"])
    for mode, sampling in MODES.items():
        doc["modes"][mode] = {"sampling": sampling, "prefixes": []}
        for i, p in enumerate(PREFIXES if mode == "agents" else PREFIXES[:PLAIN_PREFIXES]):
            out = [None] * samples
            for pos in range(0, samples, n):
                th = []
                for j in range(pos, min(pos + n, samples)):
                    body = {"model": "qwen3.8", "prompt": ids[i], "max_tokens": tokens, "logprobs": 1, **sampling}
                    th.append(threading.Thread(target=lambda body=body, j=j: out.__setitem__(j, post(body))))
                for t in th:
                    t.start()
                for t in th:
                    t.join()
            full, short, first, errs = [], 0, {}, 0
            for r in out:
                if not isinstance(r, dict) or "choices" not in r:
                    errs += 1
                    continue
                c = r["choices"][0]
                toks = (c.get("logprobs") or {}).get("tokens") or []
                if not toks:
                    short += 1
                    continue
                full.append(toks)
                first[toks[0]] = first.get(toks[0], 0) + 1
                short += len(toks) < tokens  # ended early: its next token was a stop token
            rec = {"i": i, "prompt": p, "samples": samples, "n": len(full), "short": short, "errors": errs, "first": first}
            if full:
                x1 = max(first, key=first.get)
                sel = [t for t in full if t[0] == x1]
                # the prefix followed by its most common first token, as token ids, when that
                # is one more token than the prefix (the text is tokenized again to find its id)
                req = urllib.request.Request(BASE + "/tokenize", data=json.dumps({"model": "qwen3.8", "prompt": p + x1}).encode(), headers=H)
                with urllib.request.urlopen(req, timeout=60) as r:
                    ids2 = json.loads(r.read().decode())["tokens"]
                x1_id = ids2[-1] if ids2[:len(ids[i])] == ids[i] and len(ids2) == len(ids[i]) + 1 else None
                rec.update({"x1": x1, "x1_id": x1_id, "n_x1": len(sel),
                            # position k over the samples still alive there (a sample that
                            # stopped early ends with the stop token, so it has no later positions)
                            "pos": [dict(Counter(t[k] for t in sel if len(t) > k)) for k in range(1, tokens)],
                            "ref_first": post({"model": "qwen3.8", "prompt": ids[i], "max_tokens": 1, "logprobs": 20,
                                               "temperature": 1.0})["choices"][0]["logprobs"]["top_logprobs"][0],
                            "ref_x2": post({"model": "qwen3.8", "prompt": ids[i] + [x1_id], "max_tokens": 1, "logprobs": 20,
                                            "temperature": 1.0})["choices"][0]["logprobs"]["top_logprobs"][0]
                                     if x1_id is not None else None})
            doc["modes"][mode]["prefixes"].append(rec)
            print(f"{mode} prefix {i}: samples {len(full)} (short {short}, errors {errs}); first token "
                  f"{rec.get('x1')!r} in {rec.get('n_x1', 0) / max(len(full), 1):.1%} of them", flush=True)
            with open(out_path, "w") as f:  # what there is, after every prefix
                json.dump(doc, f)
    with open(out_path, "w") as f:
        json.dump(doc, f)
    print(f"wrote {out_path}")


def compare(paths):
    docs = [json.load(open(p)) for p in paths]
    names = [os.path.basename(p) for p in paths]
    T = min(d["tokens"] for d in docs)
    worst = {"rel": [], "ctl": [], "abs": []}
    for mode in MODES:
        for di, d in enumerate(docs):
            for rec in d["modes"][mode]["prefixes"]:
                if "x1" not in rec or "x1" not in docs[0]["modes"][mode]["prefixes"][rec["i"]]:
                    continue
                if rec["x1"] != docs[0]["modes"][mode]["prefixes"][rec["i"]]["x1"]:
                    print(f"{mode} prefix {rec['i']} {names[di]}: another most common first token - not compared")
                    continue
                # the control and the absolute test of the second token: against the server's probabilities
                for what, obs, ref in (("first", rec["first"], rec["ref_first"]), ("second", rec["pos"][0], rec["ref_x2"])):
                    if not ref or not obs:
                        continue
                    chi2, df, ns, cats, pooled = test([obs], [expected(ref, mode)])
                    p = chi2_sf(chi2, df)
                    top = max(pooled, key=pooled.get)
                    print(f"{mode:<6} prefix {rec['i']} {names[di]:<28} {what:<6} n={ns[0]:>5} chi2 {chi2:7.1f} df {df:>2} p {p:.4f} "
                          f"top {top!r} seen {pooled[top] / ns[0]:.1%} expected {expected(ref, mode).get(top, 0):.1%}"
                          f"{'  DIFF' if p < 0.01 else ''}")
                    worst["ctl" if what == "first" else "abs"].append(p)
                if di == 0:
                    continue
                base = docs[0]["modes"][mode]["prefixes"][rec["i"]]
                for k in range(T - 1):  # positions 2..T given the first token: candidate against the base
                    a, b = base["pos"][k], rec["pos"][k]
                    if not a or not b:
                        continue
                    chi2, df, ns, cats, pooled = test([a, b], [None, None])
                    p = chi2_sf(chi2, df)
                    top = max(pooled, key=pooled.get)
                    print(f"{mode:<6} prefix {rec['i']} {names[di]:<28} pos {k + 2:<5} n={ns[0]:>5}+{ns[1]:<5} chi2 {chi2:7.1f} df {df:>2} "
                          f"p {p:.4f} top {top!r} {a.get(top, 0) / ns[0]:.1%} vs {b.get(top, 0) / ns[1]:.1%}"
                          f"{'  DIFF' if p < 0.01 else ''}")
                    worst["rel"].append(p)
    for what, label in (("ctl", "the first token, the control"), ("abs", "the second token against the server's probabilities"),
                        ("rel", "positions 2..T against the base")):
        ps = worst[what]
        if ps:
            low = sum(1 for p in ps if p < 0.01)
            comb = chi2_sf(-2 * sum(math.log(max(p, 1e-300)) for p in ps), 2 * len(ps))
            print(f"SUMMARY {label}: {len(ps)} tests, {low} below p=0.01 ({len(ps) * 0.01:.1f} expected by chance), "
                  f"smallest p {min(ps):.2e}; combined (Fisher) p {comb:.2e}")


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare(sys.argv[sys.argv.index("--compare") + 1:])
    else:
        a = [x for x in sys.argv[1:] if not x.startswith("--")]
        measure(a[0], int(a[1]) if len(a) > 1 else 600, int(a[2]) if len(a) > 2 else 16,
                int(a[3]) if len(a) > 3 else 12, "--smoke" in sys.argv)
