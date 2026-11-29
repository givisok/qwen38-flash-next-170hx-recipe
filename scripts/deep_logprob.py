#!/usr/bin/env python3
"""Teacher-forced logprobs over a long text, band by band (stdlib only).

The battery's logprob gate reads two short texts (7.5k and 29k positions).
This one reads one long text and reports by band, so a change that only
shows past some depth (the 262,144 rope boundary, the sparse-attention
selection, the state carried across blocks) is visible instead of averaged
away.

  python3 deep_logprob.py <tag> <corpus.txt> [--band 50000] [--out DIR]
      runs the text through /v1/completions with prompt_logprobs, prints a
      line per band, and writes <out>/<tag>.<corpus>.{json,bin}
  python3 deep_logprob.py --compare old.bin new.bin [--band 50000]
      per band: the two means, the signed and absolute movement, top-1 flips;
      refuses two runs whose token ids differ

The .bin file holds, in order, the count and then three arrays of that
count: the token ids (int32), the logprob of each actual token (float32,
NaN where the server returned none) and the top-1 token id at each
position (int32).
"""

import argparse
import array
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
KEY = os.environ.get("QWEN38FN_API_KEY")  # only a live run needs it
MODEL = "qwen3.8"
H = {"Content-Type": "application/json", "Authorization": "Bearer " + (KEY or "")}


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tokenize_ids(text):
    body = {"model": MODEL, "prompt": text, "add_special_tokens": False}
    return post("/tokenize", body, timeout=600)["tokens"]


def run(tag, corpus_path, out_dir):
    if not KEY:
        sys.exit("QWEN38FN_API_KEY is not in the environment")
    name = os.path.splitext(os.path.basename(corpus_path))[0]
    text = open(corpus_path, encoding="utf-8").read()
    ids = tokenize_ids(text)
    say(f"== {tag}: {name}, {len(ids)} tokens (/tokenize)")
    t0 = time.time()
    d = post("/v1/completions", {"model": MODEL, "prompt": text, "max_tokens": 1,
                                 "temperature": 0, "logprobs": 1, "prompt_logprobs": 1})
    dt = time.time() - t0
    pl = d["choices"][0].get("prompt_logprobs") or []
    usage = d.get("usage") or {}
    lps, top1, missing = [], [], 0
    for pos in range(len(ids)):
        entry = pl[pos] if pos < len(pl) else None
        if not entry:
            lps.append(math.nan)
            top1.append(-1)
            missing += 1
            continue
        act = entry.get(str(ids[pos]))
        best = max(entry.items(), key=lambda kv: kv[1]["logprob"])
        lps.append(act["logprob"] if act else math.nan)
        top1.append(int(best[0]))
        if act is None:
            missing += 1
    say(f"  prompt_tokens {usage.get('prompt_tokens')} | positions {len(ids)} | "
        f"actual not returned {missing} | {dt:.1f} s "
        f"({(usage.get('prompt_tokens') or 0) / dt:.0f} tok/s)")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"{tag}.{name}")
    with open(base + ".bin", "wb") as f:
        array.array("i", [len(ids)]).tofile(f)
        array.array("i", ids).tofile(f)
        array.array("f", lps).tofile(f)
        array.array("i", top1).tofile(f)
    bands = band_stats(lps, top1, ids, ARGS.band)
    for b in bands:
        say(f"  @{b['start']:>8}-{b['end']:<8} n={b['n']:<7} mean {b['mean']:7.4f} | "
            f"p10 {b['p10']:7.3f} | <-3 nats {b['frac_lt3']:5.1%} | top-1 {b['top1_acc']:5.1%}")
    with open(base + ".json", "w") as f:
        json.dump({"tag": tag, "corpus": name, "tokens": len(ids), "seconds": dt,
                   "missing": missing, "bands": bands}, f, indent=1)
    say(f"  wrote {base}.{{json,bin}}")


def band_stats(lps, top1, ids, band):
    out = []
    for start in range(0, len(lps), band):
        sl = slice(start, min(start + band, len(lps)))
        vals = sorted(v for v in lps[sl] if v == v)
        if not vals:
            continue
        n = len(vals)
        agree = sum(1 for i in range(sl.start, sl.stop) if top1[i] == ids[i])
        out.append({
            "start": start, "end": sl.stop, "n": n,
            "mean": round(sum(vals) / n, 4),
            "p10": round(vals[int(0.1 * (n - 1))], 3),
            "frac_lt3": round(sum(1 for v in vals if v < -3) / n, 4),
            "top1_acc": round(agree / max(sl.stop - sl.start, 1), 4),
        })
    return out


def load(path):
    with open(path, "rb") as f:
        head = array.array("i")
        head.fromfile(f, 1)
        n = head[0]
        ids, lps, top1 = array.array("i"), array.array("f"), array.array("i")
        ids.fromfile(f, n)
        lps.fromfile(f, n)
        top1.fromfile(f, n)
    return ids, lps, top1


def compare(a_path, b_path):
    (ia, la, ta), (ib, lb, tb) = load(a_path), load(b_path)
    if len(ia) != len(ib) or list(ia) != list(ib):
        sys.exit(f"refusing to compare: the token ids differ ({len(ia)} vs {len(ib)} tokens)")
    if list(ta) == list(tb) and list(la) == list(lb):
        print("the two runs are identical")
    print(f"{len(ia)} positions; band {ARGS.band}")
    print(f"{'band':>17} {'mean old':>9} {'mean new':>9} {'mean d':>8} {'|d| mean':>9} "
          f"{'|d| p50':>8} {'|d| p99':>8} {'top-1 flips':>11} {'top-1 old/new':>13}")
    for start in range(0, len(la), ARGS.band):
        sl = slice(start, min(start + ARGS.band, len(la)))
        ds = [lb[i] - la[i] for i in range(sl.start, sl.stop) if la[i] == la[i] and lb[i] == lb[i]]
        if not ds:
            continue
        n = len(ds)
        absd = sorted(abs(x) for x in ds)
        flips = sum(1 for i in range(sl.start, sl.stop) if ta[i] != tb[i])
        acc_a = sum(1 for i in range(sl.start, sl.stop) if ta[i] == ia[i]) / (sl.stop - sl.start)
        acc_b = sum(1 for i in range(sl.start, sl.stop) if tb[i] == ib[i]) / (sl.stop - sl.start)
        print(f"@{sl.start:>7}-{sl.stop:<8} {sum(la[i] for i in range(sl.start, sl.stop) if la[i] == la[i]) / n:9.4f} "
              f"{sum(lb[i] for i in range(sl.start, sl.stop) if lb[i] == lb[i]) / n:9.4f} "
              f"{sum(ds) / n:8.4f} {sum(absd) / n:9.4f} {absd[n // 2]:8.4f} "
              f"{absd[int(0.99 * (n - 1))]:8.3f} {flips / (sl.stop - sl.start):10.1%} "
              f"{acc_a:6.1%}/{acc_b:6.1%}")


def say(line=""):
    print(line, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?")
    ap.add_argument("corpus", nargs="?")
    ap.add_argument("--band", type=int, default=50000)
    ap.add_argument("--out", default="/root/qwen38fn/runs/jump/deep")
    ap.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"))
    ARGS = ap.parse_args()
    if ARGS.compare:
        compare(*ARGS.compare)
    elif ARGS.tag and ARGS.corpus:
        run(ARGS.tag, ARGS.corpus, ARGS.out)
    else:
        sys.exit(__doc__)
