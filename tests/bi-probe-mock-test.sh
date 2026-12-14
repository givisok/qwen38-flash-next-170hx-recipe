#!/bin/bash
# bi-probe-mock-test.sh - bi_probe.py (offer 56: upstream #69488's claim
# asked of this stack) on a stand-in server and a stand-in for the battery's
# module (the real file's format: the same functions before its first
# section's marker; one case runs the battery's real file itself). Checked:
# a server with one answer is INVARIANT; a server that answers another way
# beside decoders / beside a prefill / beside both is NOT INVARIANT with
# that company named (and the two together named when it holds the same
# company), the other companies still identical, the first differing token
# and the control's margin there on the line; the split set - the prompt's
# logprobs cold against cold-beside-another-prefill and against a
# prefix-cache hit; a control that is not reproducible, a company that gave
# no request beside it (its streams ended first), requests that cannot be
# read, a bad --sets and nothing answering give NO READING and the exit code
# 2; a server that gives no logprobs is compared by text; the sets can be
# chosen; the raw file carries the verdict and not the key.
# The server modes: stable, decoders, prefill, both (another answer beside
# that company), split-shared (other prompt logprobs beside another
# prefill), split-hit (another generation after a prefix-cache hit; a
# request with prompt_logprobs reads nothing from the cache, as on the
# rig), no-cache (no hit comes), gen-noisy (generations of long prompts
# only are not reproducible), noisy (every request its own bits), flaky
# (requests beside streams fail), text-only, text-stable (no logprobs in
# the answers).
# Nothing here touches a server, docker or the rig: the server is a Python
# stand-in on 127.0.0.1.
#   usage: tests/bi-probe-mock-test.sh [the script] [the battery's real file]
#          (default: scripts/bi_probe.py and scripts/std_battery.py of the
#          repository)
set -u
S=${1:-$(dirname "$0")/../scripts/bi_probe.py}
REAL=${2:-$(dirname "$0")/../scripts/std_battery.py}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/bi-mock.XXXXXX)
trap 'pkill -f "$T/[s]erver-template.py" 2>/dev/null; [ "${KEEP:-}" = 1 ] || rm -rf "$T"' EXIT   # KEEP=1: the outputs stay in $T
ok=0; bad=0
check() {  # $1 = what, $2.. = shell tests
  local what=$1; shift
  if "$@"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "   FAILED: $what"; fi
}
grepq() { grep -qE "$1" "$2" 2>/dev/null; }
lines() { grep -cE "$1" "$2" 2>/dev/null || true; }
notgrepq() { ! grep -qE "$1" "$2" 2>/dev/null; }

cat > "$T/server-template.py" <<'PY'
import json
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = sys.argv[1]                # stable | decoders | prefill | both | split-shared | split-hit (another generation after a prefix-cache hit) | noisy | gen-noisy (only generations of long prompts) | flaky | text-only | text-stable | refuses | decode-down | no-cache
STREAM_HOLD = float(sys.argv[2])  # seconds a stream lasts
G_DELAY = float(sys.argv[3])      # seconds before a greedy answer
LONG_HOLD = float(sys.argv[4])    # seconds before a prompt of the probe's split length is answered
FLIP_AT = 84                      # the token where a near tie is decided by the company
lock = threading.Lock()
state = {"streams": 0, "prefills": 0, "g": 0}
seen, seen_short = [], set()      # the stand-in's prefix cache: long prompts by their ids, short ones whole


def ids_of(text):
    return [zlib.crc32(w.encode()) % 100000 for w in text.split()]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, d, code=200):
        data = json.dumps(d).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/tokenize":
            ids = ids_of(body["prompt"]) if isinstance(body["prompt"], str) else list(body["prompt"])
            return self.reply({"count": len(ids), "max_model_len": 1048576, "tokens": ids})
        if self.path != "/v1/completions":
            return self.reply({"error": {"message": "no such path"}}, 404)
        p = body.get("prompt")
        ids = ids_of(p) if isinstance(p, str) else list(p)
        salted = body.get("cache_salt") is not None
        if MODE == "refuses" and body.get("logprobs") and body.get("max_tokens", 0) > 1:
            return self.reply({"error": {"message": "logprobs are not served with generation here", "type": "BadRequestError",
                                         "code": 400}}, 400)
        if body.get("stream"):
            return self.stream(ids)
        if body.get("prompt_logprobs"):
            return self.long_prompt(ids, salted)
        if body.get("max_tokens") == 1:
            return self.prefill(ids, salted)
        if body.get("max_tokens", 0) > 1:    # a request with generation, with or without logprobs
            if MODE == "decode-down":
                return self.reply({"error": {"message": "the engine is away", "type": "ServiceUnavailableError",
                                             "code": 503}}, 503)
            return self.greedy(body, ids)
        self.reply({"error": {"message": "not understood"}}, 400)

    def stream(self, ids):
        with lock:
            state["streams"] += 1
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            end = time.time() + STREAM_HOLD
            k = 0
            while time.time() < end:
                d = {"id": "c", "object": "text_completion", "created": 0, "model": "qwen3.8",
                     "choices": [{"index": 0, "text": f"word{k} ", "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()
                k += 1
                time.sleep(0.05)
            d = {"id": "c", "object": "text_completion", "created": 0, "model": "qwen3.8", "choices": [],
                 "usage": {"prompt_tokens": len(ids), "completion_tokens": 50, "total_tokens": len(ids) + 50}}
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\ndata: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with lock:
                state["streams"] -= 1

    def usage(self, ids, out, cached):
        return {"prompt_tokens": len(ids), "completion_tokens": out, "total_tokens": len(ids) + out,
                "prompt_tokens_details": {"cached_tokens": cached}}

    def prefill(self, ids, salted):
        """a prompt of the company: twice the split length, so still prefilling when a shorter one is done"""
        with lock:
            state["prefills"] += 1
            if not salted:
                seen.append(list(ids))
        try:
            time.sleep(2 * LONG_HOLD)
            self.reply({"id": "r", "object": "text_completion", "created": 0, "model": "qwen3.8",
                        "choices": [{"index": 0, "text": "OK", "logprobs": None, "finish_reason": "length"}],
                        "usage": self.usage(ids, 1, 0)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with lock:
                state["prefills"] -= 1

    def long_prompt(self, ids, salted):
        """a prompt with its prompt_logprobs: as the engine gives it, such a request reads nothing from the prefix
        cache (cached 0), whatever was asked before it - on 2026-12-14 production answered so"""
        with lock:
            other = state["prefills"]
            if not salted:
                seen.append(list(ids))
        time.sleep(LONG_HOLD)
        changed = MODE == "split-shared" and other > 0
        pl = []
        for pos in range(len(ids)):
            if pos == 0:
                pl.append(None)
                continue
            lp = -0.5 - (pos % 17) / 100
            # as the server gives it: the prompt's own token, and the top-1 beside it when it is another
            entry = {f"token_id:{ids[pos]}": {"logprob": lp}}
            if changed and pos % (50 if MODE == "split-shared" else 30) == 0:
                entry[f"token_id:{ids[pos]}"] = {"logprob": lp + 0.001}
                entry[f"token_id:{ids[pos] + 1}"] = {"logprob": lp + 0.0015}
            pl.append(entry)
        self.reply({"id": "r", "object": "text_completion", "created": 0, "model": "qwen3.8",
                    "choices": [{"index": 0, "text": "OK", "logprobs": None, "finish_reason": "length",
                                 "prompt_logprobs": pl}],
                    "usage": self.usage(ids, 1, 0)})

    def greedy(self, body, ids):
        with lock:
            state["g"] += 1
            g, s, p = state["g"], state["streams"], state["prefills"]
            key = tuple(ids)
            long = not isinstance(body.get("prompt"), str)   # a prompt of token ids: the split set's
            salted = body.get("cache_salt") is not None
            cached = 0
            if not salted and MODE != "no-cache":
                if long:   # the long prompts' prefix cache: whole blocks of 16 of an unsalted prompt asked before
                    for prev in seen:
                        k = 0
                        while k < min(len(prev), len(ids)) and prev[k] == ids[k]:
                            k += 1
                        cached = max(cached, k // 16 * 16)
                    seen.append(list(ids))
                else:
                    cached = len(ids) if key in seen_short else 0
                    seen_short.add(key)
            hit = long and cached > 0
        time.sleep(G_DELAY)
        if MODE == "flaky" and s > 0:
            return self.reply({"error": {"message": "the stand-in fails this one"}}, 500)
        own = MODE == "noisy" or (MODE == "gen-noisy" and long)   # every request its own bits: the control pair differs
        dep = own or (MODE in ("decoders", "text-only") and s > 0) or (MODE == "prefill" and p > 0) \
            or (MODE == "both" and s > 0 and p > 0) or (MODE == "split-hit" and hit)
        n = body["max_tokens"]
        toks, lps, tops, words = [], [], [], []
        for i in range(n):
            flip = own or (dep and i >= FLIP_AT)
            t = 1000 + i + (1 if flip else 0)
            lp = -0.1 - (i % 7) / 100 + (0.0007 if flip else 0.0) + (g * 1e-6 if own else 0.0)
            m = 0.0012 if i == FLIP_AT else 0.5 + (i % 13) / 10
            toks.append(f"token_id:{t}")
            lps.append(lp)
            tops.append({f"token_id:{t}": {"logprob": lp}, f"token_id:{9000 + i}": {"logprob": lp - m}})
            words.append(f"WORD{i} " if flip else f"word{i} ")
        lg = None if MODE in ("text-only", "text-stable") or not body.get("logprobs") else {
            "tokens": toks, "token_logprobs": lps, "top_logprobs": tops, "text_offset": [3 * i for i in range(n)]}
        self.reply({"id": "r", "object": "text_completion", "created": 0, "model": "qwen3.8",
                    "choices": [{"index": 0, "text": "".join(words), "logprobs": lg, "finish_reason": "length"}],
                    "usage": self.usage(ids, n, cached)})


class Server(ThreadingHTTPServer):
    daemon_threads = True


srv = Server(("127.0.0.1", 0), H)
print(f"http://127.0.0.1:{srv.server_address[1]}", flush=True)
srv.serve_forever()
PY

# the stand-in for the battery's module: its functions as the file has them, its section marker at the end
mk_battery() {  # $1 = path, $2 = the stand-in server's address
  cat > "$1" <<PY
import json
import time
import urllib.request

BASE = "$2"
H = {"Content-Type": "application/json"}


def post(body, timeout=1800):
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post_stream(body, timeout=1800):
    """Return (ttft_s, total_s, n_tokens, text)."""
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time()
    ttft = None
    n = 0
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if not d.get("choices"):
                n = n or (d.get("usage") or {}).get("completion_tokens") or 0
                continue
            ch = d["choices"][0]
            delta = ch.get("text") or ""
            if delta and ttft is None:
                ttft = time.time() - t0
            if delta:
                text.append(delta)
            if ch.get("finish_reason"):
                n = ch.get("completion_tokens") or d.get("usage", {}).get("completion_tokens") or 0
    total = time.time() - t0
    return ttft, total, n, "".join(text)


def filler(target_tokens, nonce):
    return " ".join(f"r{nonce}-{i}" for i in range(max(4, target_tokens // 10)))


TASKS = [
    ("code", "Write a Python function that sorts a list of dictionaries by the key 'name'. Reply with code only."),
]

print("PLE status line: not ours")
print("=== 1. SOLO TG (code battery, temp 0, 400 tok, x2 rounds) ===")
PY
}

server() {  # $1 = mode, $2 = seconds a stream lasts, $3 = seconds before a greedy answer, $4 = seconds before a split-length prompt is answered; prints the stand-in's address
  local m=$1 i
  python3 -I "$T/server-template.py" "$m" "$2" "$3" "$4" > "$T/server-$m.out" 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do grep -q '^http://' "$T/server-$m.out" 2>/dev/null && break; sleep 0.2; done
  head -n 1 "$T/server-$m.out"
}

EXTRA=()
go() {  # $1 = the case's output file, $2 = the battery's file, $3.. = assignments for env; prints the exit code
  local out=$1 bat=$2; shift 2
  env BATTERY="$bat" STREAM_WAIT=0.3 PREFILL_WAIT=0.2 "$@" python3 -I "$S" t1 --repeats 2 --streams 3 --stream-tokens 50 \
    --prefills 1 --prefill-tokens 2000 --split-tokens 2000 --out "$T/out" ${EXTRA[@]+"${EXTRA[@]}"} > "$out" 2>&1 < /dev/null
  echo $?
}
controls() { [ "$(lines '^   control, alone(, after)?: identical=True' "$1")" = 2 ]; }

echo "== 1 a server with one answer: INVARIANT, every request beside its company, both controls identical"
b=$(server stable 1.5 0.1 0.5); mk_battery "$T/battery-stable.py" "$b"
rc=$(go "$T/stable.out" "$T/battery-stable.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "the battery head's own print is not in the output" notgrepq "PLE status line" "$T/stable.out"
check "the control alone is identical, the prompt cached" grepq '^   control, alone: identical=True \| [0-9]+/[0-9]+ tokens cached of the prompt$' "$T/stable.out"
check "the control after is identical" grepq '^   control, alone, after: identical=True$' "$T/stable.out"
check "two requests beside the decoders, the three streams open at both ends" [ "$(lines '^   decoders: request [12] identical=True \| [0-9]+ logprobs compared \| in flight streams 3, prefills 0 -> streams 3, prefills 0$' "$T/stable.out")" = 2 ]
check "two beside the prefill, it open at both ends" [ "$(lines '^   prefill: request [12] identical=True \| [0-9]+ logprobs compared \| in flight streams 0, prefills 1 -> streams 0, prefills 1$' "$T/stable.out")" = 2 ]
check "two beside both, all of it open at both ends" [ "$(lines '^   both: request [12] identical=True \| [0-9]+ logprobs compared \| in flight streams 3, prefills 1 -> streams 3, prefills 1$' "$T/stable.out")" = 2 ]
check "each company is summed up" [ "$(lines '^   (decoders|prefill|both): 2 of 2 identical \(2 beside, 0 not beside, 0 not read\) in [0-9]+ s$' "$T/stable.out")" = 3 ]
check "the split control is identical, both reads cold" grepq '^   control, cold and whole: identical=True \| [0-9]+ positions the same \| [0-9]+ tokens, cached 0/0, ' "$T/stable.out"
check "cold beside another prefill: that prefill open at both ends, the read cold" grepq '^   shared, cold beside another prefill: identical=True \| [0-9]+ positions the same \| in flight streams 0, prefills 1 -> streams 0, prefills 1, cached 0, ' "$T/stable.out"
check "the hit: read through a generation, the first part cached, the answer the cold one's" grepq '^   hit, the first part cached: identical=True \| 96 of 208 tokens cached; 300 logprobs compared \| ' "$T/stable.out"
check "the hit's own control: two cold generations, both cold" grepq '^   control of the hit, two cold generations: identical=True \| 300 logprobs compared \| cached 0/0$' "$T/stable.out"
grepq '^BI-PROBE t1: INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit yes \| [0-9]+ s$' "$T/stable.out"
check "the verdict: INVARIANT, every company and both arms named" [ $? = 0 ]
check "no difference printed" notgrepq 'identical=False' "$T/stable.out"
check "the raw file carries the verdict" [ "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$T/out/t1.json")" = INVARIANT ]

echo "== 2 another answer beside decoders: NOT INVARIANT, the decoders and the two together named, the prefill and the split identical, the near tie shown"
b=$(server decoders 1.5 0.1 0.5); mk_battery "$T/battery-decoders.py" "$b"
rc=$(go "$T/decoders.out" "$T/battery-decoders.py")
check "the exit code is 0 (a reading was taken)" [ "$rc" = 0 ]
check "both requests beside the decoders differ, both printed" [ "$(lines '^   decoders: request [12] identical=False \| ' "$T/decoders.out")" = 2 ]
check "the first differing token and the control's margin there are on both lines" [ "$(lines '^   decoders: request [12] identical=False \| the text differs from char [0-9]+ of [0-9]+ / [0-9]+ bytes; logprobs differ in [0-9]+ of [0-9]+, first at token 84; the control.s margin there 0\.0012; [0-9]+ tokens differ \| in flight streams 3, prefills 0 -> streams 3, prefills 0$' "$T/decoders.out")" = 2 ]
check "beside the prefill alone: two requests, the control's" [ "$(lines '^   prefill: request [12] identical=True' "$T/decoders.out")" = 2 ]
check "beside both - the streams are there - two requests differ too" [ "$(lines '^   both: request [12] identical=False' "$T/decoders.out")" = 2 ]
check "both controls identical" controls "$T/decoders.out"
check "the company's line says zero of two" grepq '^   decoders: 0 of 2 identical \(2 beside, 0 not beside, 0 not read\)' "$T/decoders.out"
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: code: decoders 0/2, prefill 2/2, both 0/2 \| split: shared yes, hit yes \| ' "$T/decoders.out"
check "the verdict: NOT INVARIANT, the decoders and the two together named, the prefill and the split identical" [ $? = 0 ]

echo "== 3 another answer beside a prefill: the prefill and the two together named, the decoders and the split identical"
b=$(server prefill 1.5 0.1 0.5); mk_battery "$T/battery-prefill.py" "$b"
rc=$(go "$T/prefill.out" "$T/battery-prefill.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "both requests beside the prefill differ" [ "$(lines '^   prefill: request [12] identical=False \| .* first at token 84; .* in flight streams 0, prefills 1 -> streams 0, prefills 1$' "$T/prefill.out")" = 2 ]
check "beside the decoders alone: two requests, the control's" [ "$(lines '^   decoders: request [12] identical=True' "$T/prefill.out")" = 2 ]
check "beside both - the prefill is there - two requests differ too" [ "$(lines '^   both: request [12] identical=False' "$T/prefill.out")" = 2 ]
check "both controls identical" controls "$T/prefill.out"
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: code: decoders 2/2, prefill 0/2, both 0/2 \| split: shared yes, hit yes \| ' "$T/prefill.out"
check "the verdict: NOT INVARIANT, the prefill and the two together named" [ $? = 0 ]

echo "== 4 another answer beside decoders and a prefill together"
b=$(server both 1.5 0.1 0.5); mk_battery "$T/battery-both.py" "$b"
rc=$(go "$T/both.out" "$T/battery-both.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "both requests beside the two differ" [ "$(lines '^   both: request [12] identical=False \| .* in flight streams 3, prefills 1 -> streams 3, prefills 1$' "$T/both.out")" = 2 ]
check "beside the decoders alone and beside the prefill alone: four requests, all the control's" [ "$(lines '^   (decoders|prefill): request [12] identical=True' "$T/both.out")" = 4 ]
check "both controls identical" controls "$T/both.out"
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 0/2 \| split: shared yes, hit yes \| ' "$T/both.out"
check "the verdict: NOT INVARIANT, only the two together named" [ $? = 0 ]

echo "== 5 other prompt logprobs when another prompt prefills beside: the split set says so, the hit is the control's"
b=$(server split-shared 1.5 0.1 0.5); mk_battery "$T/battery-split-shared.py" "$b"
rc=$(go "$T/split-shared.out" "$T/battery-split-shared.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "the split control is identical" grepq '^   control, cold and whole: identical=True \| ' "$T/split-shared.out"
check "the shared read differs, with the count, the first position and the flips" grepq '^   shared, cold beside another prefill: identical=False \| [0-9]+ of [0-9]+ differ, first at [0-9]+, max 0\.0010, mean 0\.0010, flips [0-9]+ \(first at [0-9]+\) \| in flight streams 0, prefills 1 -> streams 0, prefills 1, cached 0, ' "$T/split-shared.out"
check "the hit is the control's" grepq '^   hit, the first part cached: identical=True \| ' "$T/split-shared.out"
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared no, hit yes \| ' "$T/split-shared.out"
check "the verdict: NOT INVARIANT, the shared read named" [ $? = 0 ]

echo "== 6 another generation after a prefix-cache hit"
b=$(server split-hit 1.5 0.1 0.5); mk_battery "$T/battery-split-hit.py" "$b"
rc=$(go "$T/split-hit.out" "$T/battery-split-hit.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "the split control is identical" grepq '^   control, cold and whole: identical=True \| ' "$T/split-hit.out"
check "the shared read is the control's" grepq '^   shared, cold beside another prefill: identical=True \| ' "$T/split-hit.out"
check "the hit differs after the cached tokens: the generation against the cold one's" grepq '^   hit, the first part cached: identical=False \| 96 of 208 tokens cached; the text differs from char [0-9]+ of [0-9]+ / [0-9]+ bytes; logprobs differ in 216 of 300, first at token 84; the control.s margin there 0\.0012; 216 tokens differ \| ' "$T/split-hit.out"
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit no \| ' "$T/split-hit.out"
check "the verdict: NOT INVARIANT, the hit named" [ $? = 0 ]

echo "== 6b no hit comes (a server that caches nothing): the hit arm is no reading - NO READING, the exit code 2"
b=$(server no-cache 1.5 0.1 0.5); mk_battery "$T/battery-no-cache.py" "$b"
rc=$(go "$T/no-cache.out" "$T/battery-no-cache.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the hit says that no hit came" grepq '^   hit: not a reading \| 0 of 208 tokens cached: no hit came \| ' "$T/no-cache.out"
check "the hit's control is identical" grepq '^   control of the hit, two cold generations: identical=True \| ' "$T/no-cache.out"
grepq '^BI-PROBE t1: NO READING \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit no reading \| [0-9]+ s$' "$T/no-cache.out"
check "the verdict: NO READING, the hit without a reading named" [ $? = 0 ]

echo "== 6c the cold generations of a long prompt are not reproducible: the hit has no control - NO READING names it"
b=$(server gen-noisy 1.5 0.1 0.5); mk_battery "$T/battery-gen-noisy.py" "$b"
rc=$(go "$T/gen-noisy.out" "$T/battery-gen-noisy.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the hit's control says the logprobs differ" grepq '^   control of the hit, two cold generations: identical=False \| the text is the same; logprobs differ in [0-9]+ of 300, first at token 0; ' "$T/gen-noisy.out"
check "the decode controls are identical (short prompts are not noisy here)" controls "$T/gen-noisy.out"
grepq '^BI-PROBE t1: NO READING \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit no reading \| the hit.s control not identical \| [0-9]+ s$' "$T/gen-noisy.out"
check "the verdict: NO READING, the hit's control named" [ $? = 0 ]

echo "== 7 a server where nothing is reproducible: the control differs - NO READING, the exit code 2"
b=$(server noisy 1.5 0.1 0.5); mk_battery "$T/battery-noisy.py" "$b"
rc=$(go "$T/noisy.out" "$T/battery-noisy.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the control alone says why: the text the same, the logprobs elsewhere" grepq '^   control, alone: identical=False \| the text is the same; logprobs differ in [0-9]+ of [0-9]+, first at token 0; the control.s margin there 0\.5000 \| [0-9]+/[0-9]+ tokens cached of the prompt$' "$T/noisy.out"
check "the control after differs too" grepq '^   control, alone, after: identical=False \| ' "$T/noisy.out"
grepq '^BI-PROBE t1: NO READING \| decode: code: .* \| control not identical \| split: .* \| [0-9]+ s$' "$T/noisy.out"
check "the verdict: NO READING, the control named as not identical" [ $? = 0 ]

echo "== 8 nothing answers: the exit code is 2, both sets say why"
mk_battery "$T/battery-dead.py" "http://127.0.0.1:9"
rc=$(go "$T/dead.out" "$T/battery-dead.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the decode set says why" grepq '^   nothing could be asked: (URLError|ConnectionRefusedError|OSError|TimeoutError)' "$T/dead.out"
check "the split set says why" grepq '^   (nothing could be asked|ERR): (URLError|ConnectionRefusedError|OSError|TimeoutError)' "$T/dead.out"
check "the verdict is NO READING" grepq '^BI-PROBE t1: NO READING \| ' "$T/dead.out"

echo "== 9 a server that fails the requests beside streams: they are counted apart, that company has no reading"
b=$(server flaky 1.5 0.1 0.5); mk_battery "$T/battery-flaky.py" "$b"
rc=$(go "$T/flaky.out" "$T/battery-flaky.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the two requests beside the decoders are not read, with the reason and the streams" [ "$(lines '^   decoders: request [12] not read \| HTTPError: .* \| in flight streams 3, prefills 0 -> streams 3, prefills 0$' "$T/flaky.out")" = 2 ]
check "the company's line counts them apart" grepq '^   decoders: 0 of 0 identical \(0 beside, 0 not beside, 2 not read\)' "$T/flaky.out"
check "both controls identical" controls "$T/flaky.out"
grepq '^BI-PROBE t1: NO READING \| decode: code: decoders no reading, prefill 2/2, both no reading \| split: shared yes, hit yes \| ' "$T/flaky.out"
check "the verdict: NO READING, the two companies without a reading named" [ $? = 0 ]

echo "== 10 the streams end while the requests run: not a reading beside them"
b=$(server stable 0.5 0.4 0.5); mk_battery "$T/battery-ended.py" "$b"
rc=$(go "$T/ended.out" "$T/battery-ended.py" STREAM_WAIT=0.3)
check "the exit code is 2" [ "$rc" = 2 ]
check "both requests say the company was not open at both ends" [ "$(lines '^   decoders: request [12] identical=True \| .* in flight streams [03], prefills 0 -> streams 0, prefills 0 \| NOT beside: its company was not open at both ends$' "$T/ended.out")" = 2 ]
check "the first saw the streams open when it started" grepq '^   decoders: request 1 identical=True \| .* in flight streams 3, prefills 0 -> streams 0, prefills 0 \| ' "$T/ended.out"
check "the company's line: none beside" grepq '^   decoders: 0 of 0 identical \(0 beside, 2 not beside, 0 not read\)' "$T/ended.out"
grepq '^BI-PROBE t1: NO READING \| decode: code: decoders no reading, prefill [0-9]+/[0-9]+, both no reading \| split: shared yes, hit yes \| ' "$T/ended.out"
check "the verdict: NO READING, the decoders and the two together named (their streams ended first), the prefill read" [ $? = 0 ]

echo "== 11 the battery's real file, pointed at the stand-in: its head loads, the probe reads the same verdict"
if [ -f "$REAL" ]; then
  b=$(server stable 1.5 0.1 0.5)
  rm -f "$T/out/t1.json"
  rc=$(env QWEN38FN_API_KEY=stand-in BI_BASE="$b" BATTERY="$REAL" STREAM_WAIT=0.3 PREFILL_WAIT=0.2 python3 -I "$S" t1 --repeats 2 --streams 3 --stream-tokens 50 --prefills 1 --prefill-tokens 2000 --split-tokens 2000 --out "$T/out" > "$T/real.out" 2>&1 < /dev/null; echo $?)
  check "the exit code is 0" [ "$rc" = 0 ]
  grepq '^BI-PROBE t1: INVARIANT \| decode: py: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit yes \| ' "$T/real.out"
  check "the verdict: INVARIANT on the real task" [ $? = 0 ]
  check "the split set ran on the real filler" grepq '^   hit, the first part cached: identical=True \| [0-9]+ of [0-9]+ tokens cached; [0-9]+ logprobs compared \| ' "$T/real.out"
  check "the key of the environment is not in the output" notgrepq 'stand-in' "$T/real.out"
  check "nor in the raw file" notgrepq 'stand-in' "$T/out/t1.json"
else
  echo "   the battery's real file is not here: $REAL (skipped)"
fi

echo "== 12 the sets can be chosen"
b=$(server split-hit 1.5 0.1 0.5); mk_battery "$T/battery-sets.py" "$b"
EXTRA=(--sets decode)
rc=$(go "$T/sets-decode.out" "$T/battery-sets.py")
check "the exit code is 0" [ "$rc" = 0 ]
grepq '^BI-PROBE t1: INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: not run \| ' "$T/sets-decode.out"
check "decode only: the split set is not run and not judged" [ $? = 0 ]
EXTRA=(--sets split)
rc=$(go "$T/sets-split.out" "$T/battery-sets.py")
check "the exit code is 0" [ "$rc" = 0 ]
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: not run \| split: shared yes, hit no \| ' "$T/sets-split.out"
check "split only: the hit is judged, the decode set is not run" [ $? = 0 ]
EXTRA=(--sets decode,other)
rc=$(go "$T/sets-bad.out" "$T/battery-sets.py")
check "an unknown set: the exit code is 2, no verdict line" [ "$rc" = 2 ]
check "the reason is printed" grepq 'error: --sets: decode, split or decode,split' "$T/sets-bad.out"
check "the prefill of the company is long enough by default (600,000: a 200,000 one is over before the request ends)" grepq 'add_argument\("--prefill-tokens", type=int, default=600000\)' "$S"
EXTRA=(--sets both)
rc=$(go "$T/sets-both.out" "$T/battery-sets.py")
check "'both' is not a value (12-14: it was taken for one on the rig): the exit code is 2" [ "$rc" = 2 ]
check "the reason names the form" grepq 'error: --sets: decode, split or decode,split' "$T/sets-both.out"
check "no verdict line" notgrepq '^BI-PROBE ' "$T/sets-bad.out"
EXTRA=()

echo "== 13 a server that gives no logprobs: compared by text and tokens"
b=$(server text-stable 1.5 0.1 0.5); mk_battery "$T/battery-text-stable.py" "$b"
rc=$(go "$T/text-stable.out" "$T/battery-text-stable.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "every request says the logprobs did not come" [ "$(lines '^   (decoders|prefill|both): request [12] identical=True \| the text is the same; no logprobs came: compared by text and tokens only \| in flight ' "$T/text-stable.out")" = 6 ]
grepq '^BI-PROBE t1: INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit yes \| ' "$T/text-stable.out"
check "one text: INVARIANT" [ $? = 0 ]
b=$(server text-only 1.5 0.1 0.5); mk_battery "$T/battery-text-only.py" "$b"
rc=$(go "$T/text-only.out" "$T/battery-text-only.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "another text beside the decoders: seen by the text" [ "$(lines '^   decoders: request [12] identical=False \| the text differs from char [0-9]+ of [0-9]+ / [0-9]+ bytes; no logprobs came: compared by text and tokens only \| in flight streams 3, prefills 0 -> streams 3, prefills 0$' "$T/text-only.out")" = 2 ]
grepq '^BI-PROBE t1: NOT INVARIANT \| decode: code: decoders 0/2, prefill 2/2, both 0/2 \| ' "$T/text-only.out"
check "the verdict: NOT INVARIANT by the text" [ $? = 0 ]

echo "== 14 a server that refuses logprobs with generation: the probe goes on by text and tokens and says so"
b=$(server refuses 1.5 0.1 0.5); mk_battery "$T/battery-refuses.py" "$b"
rc=$(go "$T/refuses.out" "$T/battery-refuses.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "the refusal is on the line, once" [ "$(lines '^   the server refuses logprobs \(HTTPError: 400\): going on by text and tokens only$' "$T/refuses.out")" = 1 ]
check "every request says the logprobs did not come" [ "$(lines '^   (decoders|prefill|both): request [12] identical=True \| the text is the same; no logprobs came: compared by text and tokens only \| in flight ' "$T/refuses.out")" = 6 ]
grepq '^BI-PROBE t1: INVARIANT \| decode: code: decoders 2/2, prefill 2/2, both 2/2 \| split: shared yes, hit yes \| ' "$T/refuses.out"
check "the verdict: INVARIANT by text and tokens, the split set with its prompt logprobs" [ $? = 0 ]

echo "== 15 a server that fails every request with generation while its prompt logprobs still answer: NO READING, not a difference"
b=$(server decode-down 1.5 0.1 0.5); mk_battery "$T/battery-decode-down.py" "$b"
rc=$(go "$T/decode-down.out" "$T/battery-decode-down.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the decode set says why" grepq '^   nothing could be asked: HTTPError: HTTP Error 503' "$T/decode-down.out"
check "the split set's control and its shared arm were read all the same" grepq '^   shared, cold beside another prefill: identical=True \| ' "$T/decode-down.out"
check "the hit is read through a generation: it could not be read here, and says so" grepq '^   hit: not read \| the cold generations: HTTPError: HTTP Error 503' "$T/decode-down.out"
grepq '^BI-PROBE t1: NO READING \| decode: code: not read \(HTTPError: HTTP Error 503.*\) \| control not identical \| split: shared yes, hit no reading \| the hit.s control not read \| ' "$T/decode-down.out"
check "the verdict: NO READING - a control that could not be read is not a difference" [ $? = 0 ]

echo "mock bi_probe: $ok ok, $bad failed"
[ "$bad" = 0 ]
