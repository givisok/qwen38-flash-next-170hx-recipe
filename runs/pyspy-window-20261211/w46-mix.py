#!/usr/bin/env python3
"""Mixed-step probe for upstream #71495 on the running server (no restart).

One draw: K decoding streams (short coding prompts, greedy, thinking off, streamed);
a 10 s CONTROL window of pure decode with py-spy on the three PP workers; then a
STORM: one long cold prompt (the code corpus, a unique cache_salt) sent while the K
streams keep decoding, py-spy from 0.5 s before the send until the answer is in.
Metrics snapshots give the engine steps per window. Everything goes to OUT/d<DRAW>/.
The API key comes from the environment and is used in the Authorization header only.

Usage: mix_run.py OUT DRAW [K] [STORM_CHARS]

w46-mix.py (offer 46, 2026-12-11) is scripts/mix_run.py with one change: the
PP workers are found by their process title as before (VLLM::Worker_PP), and a
base that titles them differently falls back to the processes that hold the
GPUs - a pid is kept only when its command line names a VLLM process, and the
window still runs, without captures, when no worker is found (workers.txt says
how they were found). A storm size of 0 sends no long prompt.
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
PS = "/root/qwen38fn/runs/nd/py-spy"
CORPUS = "/root/qwen38fn/tools/corpora/corpus-code.txt"
MODEL = "qwen3.8"

DECODER_PROMPTS = [
    "Implement an in-memory relational table in Python: create, insert, select with "
    "filters and order by, update, delete, and a simple hash join between two tables. "
    "Output only Python source. No comments, no docstrings, no markdown fences. Then add "
    "tests and the helpers this needs. Keep writing code.",
    "Write a small HTTP/1.1 server from scratch in Python using only sockets: request "
    "parsing, routing, query strings, form bodies, static files with MIME types, "
    "keep-alive, and a thread pool. Output only Python source, no comments, no markdown. "
    "Then add tests. Keep writing code.",
    "Write a SQLite-like storage engine in Python: a paged file, a slotted page format, "
    "a B-tree with split and merge, a simple cursor API, and a text dump tool. Output "
    "only Python source, no comments, no markdown fences. Then add tests and keep going.",
    "Write a regular-expression engine in Python: parser to AST, Thompson NFA, a "
    "backtracking matcher with groups, anchors, classes, greedy and lazy quantifiers, "
    "and a small test suite. Output only Python source, no comments, no markdown. Keep "
    "writing code.",
]

WANT = ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_drafts_total")


def metrics():
    req = urllib.request.Request(BASE + "/metrics", headers={"Authorization": "Bearer " + KEY})
    txt = urllib.request.urlopen(req, timeout=60).read().decode()
    out = {"t": time.time()}
    for line in txt.splitlines():
        for k in WANT:
            if line.startswith(k + "{"):
                out[k.split(":")[1]] = float(line.rsplit(" ", 1)[1])
        if line.startswith("vllm:num_requests_running{"):
            out["running"] = float(line.rsplit(" ", 1)[1])
        for head, key in (("vllm:iteration_tokens_total_sum{", "iteration_sum"),
                          ("vllm:iteration_tokens_total_count{", "iteration_count"),
                          ("vllm:num_preemptions_total{", "preemptions")):
            if line.startswith(head):
                out[key] = float(line.rsplit(" ", 1)[1])
    return out


def post_stream(body, on_chunk, stop):
    """Streaming chat completion. on_chunk(t, text) per content delta. Returns usage.
    Returns (t_first, usage, chars). Stops when `stop` is set (the server cancels)."""
    body = dict(body, model=MODEL, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t_first = None
    usage = None
    chars = 0
    resp = urllib.request.urlopen(req, timeout=600)
    try:
        for raw in resp:
            if stop.is_set():
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            ch = (d.get("choices") or [{}])[0]
            text = ((ch.get("delta") or {}).get("content")) or ""
            if text:
                t = time.time()
                if t_first is None:
                    t_first = t
                chars += len(text)
                on_chunk(t, text)
    finally:
        resp.close()
    return t_first, usage, chars


def decoder(idx, res, stop):
    body = {"messages": [{"role": "user", "content": DECODER_PROMPTS[idx % len(DECODER_PROMPTS)]}],
            "max_tokens": 12000, "temperature": 0, "top_p": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    res["t_send"] = time.time()
    res["chunks"] = []

    def on_chunk(t, text):
        if "first" not in res:
            res["first"] = t
        res["chunks"].append((t, len(text)))

    try:
        res["last"], res["usage"], res["chars"] = post_stream(body, on_chunk, stop)
    except Exception as e:  # noqa: BLE001 - the probe reports and moves on
        res["error"] = repr(e)[:200]
    res["t_end"] = time.time()


def worker_pids():
    """The PP workers, by their process title as on every base so far; a base
    that titles them differently falls back to the processes that hold the
    GPUs, and keeps a pid only when its command line names a VLLM process
    (nvidia-smi may number the processes of another namespace)."""
    pids = subprocess.run(["pgrep", "-f", "VLLM::Worker_PP"], capture_output=True, text=True).stdout.split()
    if pids:
        return pids, "pgrep VLLM::Worker_PP"
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    found = []
    for p in sorted({int(x) for x in re.findall(r"[0-9]+", out)}):
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                if b"VLLM::" in f.read(400):
                    found.append(str(p))
        except OSError:
            pass
    return found, "nvidia-smi compute apps"


def pyspy(out, tag, dur):
    procs = []
    pids, how = worker_pids()
    if tag == "ctl":
        with open(f"{out}/workers.txt", "w") as f:
            f.write(f"{how}: {' '.join(pids) or 'NONE'}\n")
    for p in pids:
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                name = f.read().replace(b"\0", b" ").decode(errors="replace").split()[0].replace("VLLM::", "").split("(")[0]
        except (OSError, IndexError):
            continue
        cmd = [PS, "record", "--nonblocking", "-r", "100", "-d", str(dur), "--threads", "--idle",
               "--format", "raw", "-p", p, "-o", f"{out}/raw_{tag}_{name}_{p}.txt"]
        log = open(f"{out}/pyspy_{tag}_{name}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log))
    if not procs:
        print(f"  py-spy: no worker found ({how}): the window runs without captures", flush=True)
    return procs


def power_sampler(out, stop):
    with open(f"{out}/power.csv", "w") as f:
        f.write("t,util0,util1,util2,w0,w1,w2\n")
        while not stop.is_set():
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            vals = [v.strip() for row in r.strip().splitlines() for v in row.split(",")]
            f.write(f"{time.time():.3f},{','.join(vals[:6])}\n")
            f.flush()
            time.sleep(1.0)


def main():
    out, draw = sys.argv[1], int(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    nchars = int(sys.argv[4]) if len(sys.argv) > 4 else 540_000
    out = os.path.join(out, f"d{draw}")  # one directory per draw (two draws once overwrote each other)
    os.makedirs(out, exist_ok=True)
    with open(CORPUS, encoding="utf-8") as f:
        text = f.read(nchars)
    print(f"=== draw {draw} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} out={out} K={k} storm_chars={nchars}")
    m_start = metrics()
    stop = threading.Event()
    ps_stop = threading.Event()
    results = [{} for _ in range(k)]
    threads = [threading.Thread(target=decoder, args=(i, results[i], stop)) for i in range(k)]
    for t in threads:
        t.start()
    threading.Thread(target=power_sampler, args=(out, ps_stop), daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 90 and not all(r.get("first") for r in results):
        time.sleep(0.2)
    not_started = [i for i, r in enumerate(results) if not r.get("first")]
    print(f"decoders started in {time.time() - t0:.2f} s; not streaming yet: {not_started}")
    start = max(r["first"] for r in results if r.get("first")) + 2.0
    while time.time() < start:
        time.sleep(0.05)

    # control window: pure decode
    m_c0 = metrics()
    ctl = pyspy(out, "ctl", 10)
    time.sleep(10)
    m_c1 = metrics()
    for pr in ctl:
        pr.wait()

    # storm window
    storm = {}

    def storm_call():
        body = {"messages": [{"role": "user", "content": text + "\n\nReply with the single word OK."}],
                "max_tokens": 8, "temperature": 0, "top_p": 1,
                "chat_template_kwargs": {"enable_thinking": False},
                "cache_salt": f"gdnmix-{draw}-{time.time_ns() // 1000}"}
        storm["t_send"] = time.time()
        try:
            storm["first"], storm["usage"], _ = post_stream(body, lambda t, s: None, threading.Event())
        except Exception as e:  # noqa: BLE001
            storm["error"] = repr(e)[:200]
        storm["t_done"] = time.time()

    st = pyspy(out, "storm", 60)
    time.sleep(0.5)
    m_s0 = metrics()
    th = threading.Thread(target=storm_call)
    th.start()
    th.join()
    m_s1 = metrics()
    for pr in st:
        pr.send_signal(signal.SIGINT)
    for pr in st:
        pr.wait()
    time.sleep(1.0)
    stop.set()
    for t in threads:
        t.join(timeout=30)
    ps_stop.set()
    time.sleep(1.2)
    m_end = metrics()

    # decoder rates per slice (tokens estimated from characters, calibrated by usage)
    ts, te = storm.get("t_send"), storm.get("first") or storm.get("t_done")
    slices = {"A_pure_before": (ts - 8.0, ts - 1.0), "B_storm": (ts + 0.5, te - 0.2), "C_after": (te + 1.0, te + 2.5)}
    # tokens per decoder: usage when the stream ended by itself, else the mean
    # chars-per-token of those that did (the streams cut by the probe report no usage)
    cpt = [(r.get("chars") or 0) / r["usage"]["completion_tokens"]
           for r in results if r.get("usage") and r["usage"].get("completion_tokens") and r.get("chars")]
    cpt_default = sum(cpt) / len(cpt) if cpt else 3.6
    toks = []
    for r in results:
        tot = sum(c for _, c in r["chunks"])
        u = (r.get("usage") or {}).get("completion_tokens")
        toks.append(u if u else tot / cpt_default)
    rates = {}
    for name, (a, b) in slices.items():
        per = []
        for r, tok in zip(results, toks):
            tot = sum(c for _, c in r["chunks"])
            if not tot or not tok:
                continue
            sl = sum(c for t, c in r["chunks"] if a <= t < b)
            per.append(sl / tot * tok / (b - a))
        rates[name] = per
    with open(f"{out}/decoders.json", "w") as f:
        json.dump([{k2: v for k2, v in r.items() if k2 != "chunks"} | {"chunks": r.get("chunks", [])}
                   for r in results], f)
    u = storm.get("usage") or {}
    summary = {
        "draw": draw, "k": k, "storm_chars": nchars,
        "storm_prompt_tokens": u.get("prompt_tokens"), "storm_ttft_s": (te - ts) if ts and te else None,
        "storm_prefill_tok_s": (u.get("prompt_tokens") / (te - ts)) if ts and te and u.get("prompt_tokens") else None,
        "storm_error": storm.get("error"), "decoder_errors": {i: r.get("error") for i, r in enumerate(results) if r.get("error")},
        "decoder_completion_tokens": toks,
        "decoder_completion_tokens_reported": [(r.get("usage") or {}).get("completion_tokens") for r in results],
        "decoder_chars_per_token": cpt_default,
        "decoder_rates_tok_s": rates,
        "decoder_rate_mean": {n: (sum(v) / len(v) if v else None) for n, v in rates.items()},
        "metrics": {"start": m_start, "c0": m_c0, "c1": m_c1, "s0": m_s0, "s1": m_s1, "end": m_end},
        "window_ctl_s": m_c1["t"] - m_c0["t"], "window_storm_s": m_s1["t"] - m_s0["t"],
    }
    with open(f"{out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"storm: prompt_tokens={u.get('prompt_tokens')} ttft={summary['storm_ttft_s'] and round(summary['storm_ttft_s'], 2)} s "
          f"prefill={summary['storm_prefill_tok_s'] and round(summary['storm_prefill_tok_s'])} tok/s error={storm.get('error')}")
    for n, v in rates.items():
        print(f"  decoders {n}: " + " ".join(f"{x:.1f}" for x in v) + f"  mean {summary['decoder_rate_mean'][n] and round(summary['decoder_rate_mean'][n], 1)} tok/s")
    print("  decoder errors:", summary["decoder_errors"])
    print(f"  ctl window {summary['window_ctl_s']:.2f} s: drafts +{m_c1['spec_decode_num_drafts_total'] - m_c0['spec_decode_num_drafts_total']:.0f} "
          f"iter +{m_c1.get('iteration_count', 0) - m_c0.get('iteration_count', 0):.0f} "
          f"iter_tokens +{m_c1.get('iteration_sum', 0) - m_c0.get('iteration_sum', 0):.0f}")
    print(f"  storm window {summary['window_storm_s']:.2f} s: drafts +{m_s1['spec_decode_num_drafts_total'] - m_s0['spec_decode_num_drafts_total']:.0f} "
          f"iter +{m_s1.get('iteration_count', 0) - m_s0.get('iteration_count', 0):.0f} "
          f"iter_tokens +{m_s1.get('iteration_sum', 0) - m_s0.get('iteration_sum', 0):.0f} "
          f"accepted +{m_s1['spec_decode_num_accepted_tokens_total'] - m_s0['spec_decode_num_accepted_tokens_total']:.0f} "
          f"preemptions +{m_s1.get('preemptions', 0) - m_s0.get('preemptions', 0):.0f}")
    print("  metric keys:", sorted(k for k in m_s1 if k != "t"))
    health = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "8",
                             "http://127.0.0.1:8080/health"], capture_output=True, text=True).stdout
    logs = subprocess.run("docker logs qwen-intel 2>&1 | grep -cE 'ERROR|Traceback \\(most recent call last\\)'", shell=True,
                          capture_output=True, text=True).stdout.strip()
    print(f"health after: {health} errors {logs}")


if __name__ == "__main__":
    main()
