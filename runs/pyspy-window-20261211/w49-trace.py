#!/usr/bin/env python3
"""w49-trace.py OUT K [MODE...] - the GPU profile of the stack that serves
(offer 49, 2026-12-11): what every PP stage's GPU is given per step and how
long the hand-off makes the stage wait. torch profiler through the server's own
/start_profile and /stop_profile (the serving config must carry a
profiler-config block); nothing else is touched.

K decoding streams start and run through all the modes; a mode is one profile:
  decode   the K streams alone
  storm    one long cold prompt (the code corpus, a unique cache_salt) beside
           them, sent 0.5 s after the profiler starts
A profile lasts TRACE_S seconds (3). /stop_profile returns when every worker
has written its trace, which stops the engine meanwhile - a storm's time to
first token under the profiler is no measurement (w46-draws.sh takes the clean
one). Around every profile the server's counters are read: the steps and the
scheduler iterations it holds. w49-trace.sh copies the traces out of the
container. The API key comes from the environment and goes into the
Authorization header only.

Output: OUT/<mode>-k<K>/meta.json, OUT/trace.log, OUT/trace.out.
"""
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.request

TRACE_S = float(os.environ.get("TRACE_S", "3"))
W49_BASE = os.environ.get("W49_BASE", "http://127.0.0.1:8080")   # the mock test points it at its own server
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("w46mix", os.path.join(HERE, "w46-mix.py"))
mix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mix)

mix.BASE = W49_BASE   # the probe functions read their module's name at the call
BASE, H, CORPUS = mix.BASE, mix.H, mix.CORPUS
metrics, decoder, post_stream = mix.metrics, mix.decoder, mix.post_stream


def profile(path, body=None):
    """POST /start_profile or /stop_profile. Returns (status or error, seconds)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers=H, method="POST")
    t = time.time()
    try:
        return urllib.request.urlopen(req, timeout=600).status, time.time() - t
    except Exception as e:  # noqa: BLE001 - the probe reports and moves on
        return repr(e)[:200], time.time() - t


def delta(a, b):
    return {k: b[k] - a.get(k, 0) for k in ("spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total",
                                            "iteration_count", "iteration_sum") if k in b}


def main():
    args = sys.argv[1:]
    if len(args) < 2 or not args[1].isdigit():
        print(__doc__)
        return 2
    out, k = args[0], int(args[1])
    modes = args[2:] or ["decode", "storm"]
    for m in modes:
        if m not in ("decode", "storm"):
            print(f"unknown mode {m}")
            return 2
    os.makedirs(out, exist_ok=True)
    with open(os.environ.get("W49_CORPUS", CORPUS), encoding="utf-8") as f:
        text = f.read(540_000)
    print(f"=== w49-trace {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} out={out} K={k} modes={modes} trace {TRACE_S} s", flush=True)
    stop = threading.Event()
    results = [{} for _ in range(k)]
    threads = [threading.Thread(target=decoder, args=(i, results[i], stop)) for i in range(k)]
    for t in threads:
        t.start()
    t0 = time.time()
    while time.time() - t0 < 90 and not all(r.get("first") for r in results):
        time.sleep(0.2)
    print(f"decoders started in {time.time() - t0:.2f} s; not streaming yet: {[i for i, r in enumerate(results) if not r.get('first')]}", flush=True)
    time.sleep(3.0)

    meta = {"k": k, "trace_s": TRACE_S, "modes": []}
    for i, mode in enumerate(modes):
        d = os.path.join(out, f"{mode}-k{k}")
        os.makedirs(d, exist_ok=True)
        prefix = f"{mode}k{k}-{i}-{time.time_ns() // 1_000_000}"
        row = {"mode": mode, "prefix": prefix, "t": time.time()}
        if mode == "storm":
            row["start"] = profile("/start_profile", {"profile_prefix": prefix})
            time.sleep(0.5)
            row["m0"] = metrics()
            storm = {}

            def storm_call():
                body = {"messages": [{"role": "user", "content": text + "\n\nReply with the single word OK."}],
                        "max_tokens": 8, "temperature": 0, "top_p": 1,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "cache_salt": f"w49trace-{prefix}"}
                storm["t_send"] = time.time()
                try:
                    storm["first"], storm["usage"], _ = post_stream(body, lambda t, s: None, threading.Event())
                except Exception as e:  # noqa: BLE001
                    storm["error"] = repr(e)[:200]
                storm["t_done"] = time.time()

            th = threading.Thread(target=storm_call)
            th.start()
            time.sleep(TRACE_S)
            row["m_trace_end"] = metrics()
            row["stop"] = profile("/stop_profile")
            th.join(timeout=600)
            row["m1"] = metrics()
            u = storm.get("usage") or {}
            row["storm"] = {"prompt_tokens": u.get("prompt_tokens"), "error": storm.get("error"),
                            "ttft_under_profiler_s": (storm["t_done"] - storm["t_send"]) if storm.get("t_send") else None}
            print(f"{mode}: under the profiler the prompt took {row['storm']['ttft_under_profiler_s'] and round(row['storm']['ttft_under_profiler_s'], 2)} s "
                  f"({u.get('prompt_tokens')} tokens) error={storm.get('error')}", flush=True)
        else:
            row["start"] = profile("/start_profile", {"profile_prefix": prefix})
            row["m0"] = metrics()
            time.sleep(TRACE_S)
            row["m_trace_end"] = metrics()
            row["stop"] = profile("/stop_profile")
            row["m1"] = metrics()
        traced = delta(row["m0"], row["m_trace_end"])
        row["traced"] = traced
        drafts = traced["spec_decode_num_drafts_total"]
        wall = row["m_trace_end"]["t"] - row["m0"]["t"]
        row["ms_per_step_under_profiler"] = 1000 * wall / (drafts / k) if drafts else None
        meta["modes"].append(row)
        print(f"{mode}: start {row['start']}, traced {wall:.2f} s = {drafts / k:.0f} steps, {traced.get('iteration_count', 0):.0f} scheduler iterations, "
              f"{traced.get('iteration_sum', 0):.0f} tokens; {row['ms_per_step_under_profiler'] and round(row['ms_per_step_under_profiler'], 1)} ms/step; stop {row['stop']}", flush=True)
        time.sleep(3.0)

    stop.set()
    for t in threads:
        t.join(timeout=30)
    meta["decoder_errors"] = {i: r.get("error") for i, r in enumerate(results) if r.get("error")}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("decoder errors:", meta["decoder_errors"])
    print("health after:", mix.subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "8",
                                               "http://127.0.0.1:8080/health"], capture_output=True, text=True).stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
