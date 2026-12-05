#!/usr/bin/env python3
"""prose_fp.py [waves=2] - the sd_bench prose wave as non-stream requests
(8 x the same prompt, temperature 0, max_tokens 400, thinking off): tokens
and a fingerprint of every answer. The same fingerprints on two stacks mean
both decode this lane to the same text; different ones mean the numerics of
the two stacks differ somewhere on this lane."""
import hashlib, json, os, sys, threading, time, urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import sd_bench as B

H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
waves = int(sys.argv[1]) if len(sys.argv) > 1 else 2

def one(out, idx):
    body = {"model": "qwen3.8", "messages": [{"role": "user", "content": B.PROSE}], "max_tokens": 400,
            "temperature": 0, "top_p": 1, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(B.BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
        c = d["choices"][0]
        out[idx] = (d["usage"]["completion_tokens"], hashlib.sha1(c["message"]["content"].encode()).hexdigest()[:12],
                    c["finish_reason"], (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
    except Exception as e:  # reported, the wave goes on
        out[idx] = (0, "ERR " + repr(e)[:60], "", None)

B.warmup()
for w in range(waves):
    time.sleep(2)
    out = [None] * 8
    th = [threading.Thread(target=one, args=(out, i)) for i in range(8)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    fps = sorted(set(o[1] for o in out))
    print(f"== prose fingerprints wave {w + 1} ({time.time() - t0:.2f} s): tokens {sorted(set(o[0] for o in out))} "
          f"finish {sorted(set(o[2] for o in out))} cached {sorted(set(str(o[3]) for o in out))} | "
          f"{len(fps)} distinct of 8: {' '.join(fps)}")
    sys.stdout.flush()
