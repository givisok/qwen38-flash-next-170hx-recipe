#!/bin/bash
# greedy-under-load-mock-test.sh - greedy-under-load.py (offer 54) on a
# stand-in server and a stand-in for the battery's module (the real file's
# format: the same functions before its first section's marker). Checked:
# every pair is printed whether it differs or not (the version that ran on
# 2026-12-11 stopped at the first difference), the streams still running
# are on every line, a request that cannot be asked is counted apart and
# the script goes on, a stream cut short does not stop the pairs, nothing
# answering gives the exit code 2. The server modes: stable (one answer
# always), dependent (another answer while streams run), flaky (every
# third greedy request fails). Nothing here touches a server, docker or
# the rig: the server is a Python stand-in on 127.0.0.1.
#   usage: tests/greedy-under-load-mock-test.sh [the script]   (default:
#          runs/pyspy-window-20261211/greedy-under-load.py)
set -u
S=${1:-$(dirname "$0")/../runs/pyspy-window-20261211/greedy-under-load.py}
[ -f "$S" ] || { echo "the script is not found: $S" >&2; exit 2; }
T=$(mktemp -d /tmp/gul-mock.XXXXXX)
trap 'pkill -f "$T/[s]erver-template.py" 2>/dev/null; rm -rf "$T"' EXIT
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = sys.argv[1]          # stable | dependent | flaky
HOLD = float(sys.argv[2])   # seconds a stream lasts
DELAY = float(sys.argv[3])  # seconds before a greedy answer
lock = threading.Lock()
state = {"streams": 0, "greedy": 0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if body.get("stream"):
            with lock:
                state["streams"] += 1
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                end = time.time() + HOLD
                k = 0
                while time.time() < end:
                    d = {"id": "c", "object": "text_completion", "created": 0, "model": "m",
                         "choices": [{"index": 0, "text": f"word{k} ", "finish_reason": None}]}
                    self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                    self.wfile.flush()
                    k += 1
                    time.sleep(0.05)
                d = {"id": "c", "object": "text_completion", "created": 0, "model": "m", "choices": [],
                     "usage": {"prompt_tokens": 1600, "completion_tokens": 50, "total_tokens": 1650}}
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with lock:
                    state["streams"] -= 1
            return
        with lock:
            state["greedy"] += 1
            g, s = state["greedy"], state["streams"]
        if DELAY:
            time.sleep(DELAY)
        if MODE == "flaky" and g % 3 == 0:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "the stand-in fails this one"}}')
            return
        if MODE == "dependent" and s > 0:
            text = f"an answer under load (streams {s}, call {g})"
        else:
            text = "the alone answer, the same every time"
        d = {"id": "r", "object": "text_completion", "created": 0, "model": "m",
             "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 32, "completion_tokens": 10, "total_tokens": 42,
                       "prompt_tokens_details": {"cached_tokens": 32}}}
        data = json.dumps(d).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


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
    return "Record 3: the quarterly inventory. Ref " + nonce + ".\n"


TASKS = [
    ("code", "Write a Python function that sorts a list of dictionaries by the key 'name'. Reply with code only."),
]

print("PLE status line: not ours")
print("=== 1. SOLO TG (code battery, temp 0, 400 tok, x2 rounds) ===")
PY
}

server() {  # $1 = mode, $2 = seconds a stream lasts, $3 = seconds before a greedy answer; prints the stand-in's address
  local m=$1 hold=$2 delay=${3:-0} i
  python3 -I "$T/server-template.py" "$m" "$hold" "$delay" > "$T/server-$m.out" 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10; do grep -q '^http://' "$T/server-$m.out" 2>/dev/null && break; sleep 0.3; done
  head -n 1 "$T/server-$m.out"
}

go() {  # $1 = the case's output file, $2 = the stand-in for the battery, $3.. = assignments; prints the exit code
  local out=$1 bat=$2; shift 2
  env BATTERY="$bat" START_WAIT=0.5 "$@" python3 -I "$S" 3 50 4 2 > "$out" 2>&1 < /dev/null
  echo $?
}

echo "== 1 a server with one answer: every pair identical, all of them printed, the streams counted on the line"
b=$(server stable 3.0); mk_battery "$T/battery-stable.py" "$b"
rc=$(go "$T/stable.out" "$T/battery-stable.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "the battery head's own print is not in the output" notgrepq "PLE status line" "$T/stable.out"
check "two pairs alone before the load" [ "$(lines '^alone, before the load pair' "$T/stable.out")" = 2 ]
check "four pairs under the load - not one" [ "$(lines '^under load pair' "$T/stable.out")" = 4 ]
check "two pairs alone after the load" [ "$(lines '^alone, after the load pair' "$T/stable.out")" = 2 ]
check "every under-load pair had three streams running at both of its requests" [ "$(lines '^under load pair [0-9]+: identical=True .* streams in flight 3/3$' "$T/stable.out")" = 4 ]
check "no difference printed" notgrepq "the first difference" "$T/stable.out"
check "the first line tells the first request and the load" grepq "the first request alone: .* cached 32; the load: 3 streams of 50 tokens" "$T/stable.out"
grepq "SUMMARY greedy under load: alone, before the load: 2 identical, 0 not read; under load: 4 identical, 0 not read; alone, after the load: 2 identical, 0 not read \| 3 streams of 50 tokens" "$T/stable.out"
check "the summary tells the three groups" [ $? = 0 ]

echo "== 2 a server that answers another way while streams run: all four pairs are printed, each with its difference"
b=$(server dependent 3.0); mk_battery "$T/battery-dependent.py" "$b"
rc=$(go "$T/dependent.out" "$T/battery-dependent.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "four pairs under the load printed - the first version stopped after one" [ "$(lines '^under load pair' "$T/dependent.out")" = 4 ]
check "four differences printed" [ "$(lines '^   the first difference at char' "$T/dependent.out")" = 4 ]
check "the A and B lines of each difference" [ "$(lines '^   [AB]: ' "$T/dependent.out")" = 8 ]
check "the pairs alone before the load are identical" [ "$(lines '^alone, before the load pair [0-9]+: identical=True' "$T/dependent.out")" = 2 ]
check "the pairs alone after the load are identical" [ "$(lines '^alone, after the load pair [0-9]+: identical=True' "$T/dependent.out")" = 2 ]
grepq "SUMMARY greedy under load: .*under load: 0 identical, 0 not read; alone, after the load: 2 identical" "$T/dependent.out"
check "the summary tells zero of four under the load" [ $? = 0 ]

echo "== 3 a server that fails every third greedy request: the pair is counted apart and the pairs go on"
b=$(server flaky 3.0); mk_battery "$T/battery-flaky.py" "$b"
rc=$(go "$T/flaky.out" "$T/battery-flaky.py")
check "the exit code is 0 (a reading was taken)" [ "$rc" = 0 ]
check "eight pairs were asked for" [ "$(lines '^((alone, (before|after) the load)|under load) pair' "$T/flaky.out")" = 8 ]
check "five pairs could not be read" [ "$(lines ' pair [0-9]+: not read \| a: (HTTPError: .*|ok) \| b: (HTTPError: .*|ok)$' "$T/flaky.out")" = 5 ]
check "the pairs that were read are identical" [ "$(lines ': identical=True' "$T/flaky.out")" = 3 ]
check "the summary counts them apart" grepq "SUMMARY greedy under load: alone, before the load: 1 identical, 1 not read; under load: 1 identical, 3 not read; alone, after the load: 1 identical, 1 not read" "$T/flaky.out"

echo "== 4 nothing answers: the exit code is 2, the reason is printed"
mk_battery "$T/battery-dead.py" "http://127.0.0.1:9"
rc=$(go "$T/dead.out" "$T/battery-dead.py")
check "the exit code is 2" [ "$rc" = 2 ]
check "the reason is on the line" grepq "^nothing could be asked: (URLError|ConnectionRefusedError|OSError)" "$T/dead.out"
check "one line only" [ "$(lines '' "$T/dead.out")" = 1 ]

echo "== 5 the streams end while the pairs run: the lines say how many were running at each request"
b=$(server stable 1.6 0.25); mk_battery "$T/battery-short.py" "$b"
rc=$(go "$T/short.out" "$T/battery-short.py")
check "the exit code is 0" [ "$rc" = 0 ]
check "all the pairs are printed" [ "$(lines ' pair [0-9]+:' "$T/short.out")" = 8 ]
check "the first pair had three streams at both requests" grepq "^under load pair 1: identical=True .* streams in flight 3/3$" "$T/short.out"
check "a later pair saw fewer - a reading not under load" grepq "^under load pair [0-9]+: identical=True .* streams in flight [02]/[02]$" "$T/short.out"
check "the pairs after the streams show none running" [ "$(lines '^alone, after the load pair [0-9]+: identical=True .* streams in flight 0/0$' "$T/short.out")" = 2 ]

echo "mock greedy-under-load: $ok ok, $bad failed"
[ "$bad" = 0 ]
