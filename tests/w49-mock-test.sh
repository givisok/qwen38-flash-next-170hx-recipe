#!/bin/bash
# w49-mock-test.sh <kit directory> - the kit of offer 49's GPU-profile window on
# stubs, on any machine (no rig, no server, no docker): the config with the
# profiler block (made once, never overwritten, mode 600), the trace probe
# against a stand-in server (both modes, the counters around every profile, a
# refused profiler), and its wrapper (the key lines of the log filtered, the
# traces copied out of the container, the refusal without the profiler block).
# usage: tests/w49-mock-test.sh runs/pyspy-window-20261211
# Exit status 0 when every scenario passes. About ten seconds.
K=$(readlink -f "${1:?the kit directory}")
T=$(mktemp -d /tmp/w49-mock.XXXXXX)
trap 'kill ${SPID:-0} 2>/dev/null; rm -rf "$T"' EXIT
ok=0; bad=0
check() { if [ "$1" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "  FAIL: $2"; fi; }
has() { /usr/bin/grep -qE "$2" "$1" 2>/dev/null; check $? "$3"; }
lacks() { if /usr/bin/grep -qE "$2" "$1" 2>/dev/null; then check 1 "$3"; else check 0 "$3"; fi; }
for f in w49.sh w49-go.sh w49-yml.sh w49-trace.sh w49-trace.py w49-post.sh w46-mix.py; do [ -f "$K/$f" ] || { echo "usage: $0 <kit directory> (no $f there)"; exit 2; }; done
python3 -I -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" "$K/w49-trace.py" "$K/w46-mix.py" || { echo "  FAIL: the probes do not parse"; exit 2; }

# ---- the stand-in server (threaded): counters that advance with time, streams, a profiler that answers
cat > "$T/server.py" <<'P'
import json, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
PORT = int(sys.argv[1]); T0 = time.time(); N = {"start": 0, "stop": 0}
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/metrics":
            e = time.time() - T0
            body = (f'vllm:spec_decode_num_drafts_total{{model="m"}} {int(e * 200)}\n'
                    f'vllm:spec_decode_num_accepted_tokens_total{{model="m"}} {int(e * 650)}\n'
                    f'vllm:num_requests_running{{model="m"}} 2\n'
                    f'vllm:iteration_tokens_total_sum{{model="m"}} {int(e * 9000)}\n'
                    f'vllm:iteration_tokens_total_count{{model="m"}} {int(e * 10)}\n'
                    f'vllm:num_preemptions_total{{model="m"}} 0\n')
        elif self.path == "/health":
            body = ""
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "text/plain"); self.end_headers(); self.wfile.write(body.encode())
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path in ("/start_profile", "/stop_profile"):
            N["start" if "start" in self.path else "stop"] += 1
            open(sys.argv[2], "a").write(f"{self.path} auth={'yes' if self.headers.get('Authorization') else 'NO'} {raw.decode()}\n")
            if self.path == "/stop_profile": time.sleep(0.3)
            self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers(); return
        d = json.loads(raw)
        if self.headers.get("Authorization") is None or d.get("model") != "qwen3.8" or not d.get("stream"):
            self.send_response(400); self.end_headers(); return
        storm = len(d["messages"][0]["content"]) > 100000
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        try:
            if storm:
                time.sleep(1.0)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":139242,"completion_tokens":1}}\n\ndata: [DONE]\n\n')
            else:
                for i in range(2000):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"abcdefgh"}}]}\n\n'); self.wfile.flush(); time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()   # threaded: a stream must not hold the counters
P
PORT=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
python3 -I "$T/server.py" "$PORT" "$T/profile-calls" & SPID=$!
python3 -I -c 'import os,sys,time,urllib.request
for i in range(50):
    try: urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=1); break
    except Exception: time.sleep(0.1)' "$PORT" || { echo "  FAIL: the stand-in server did not start"; exit 2; }

# ---- Y the config with the profiler block
printf 'pipeline-parallel-size: 3\napi-key: fixture-value-1\nspeculative-config:\n  method: mtp\n' > "$T/src.yml"
S="$T/src.yml" T="$T/prof.yml" bash "$K/w49-yml.sh" > "$T/yml1.out" 2>&1
check $? "Y1 w49-yml.sh ends with 0"
has "$T/yml1.out" '^made: prof\.yml sha16 [0-9a-f]{16} mode 600 bytes [0-9]+ \(source [0-9]+\)$' "Y1 made: the name, the sha16, mode 600"
has "$T/yml1.out" '^same as its source up to the appended block: yes$' "Y1 the source is kept as it was"
has "$T/yml1.out" '^profiler-config blocks: 1$' "Y1 one profiler-config block"
has "$T/prof.yml" '^profiler-config:$' "Y1 the block is in the file"
has "$T/prof.yml" '^  torch_profiler_dir: /root/prof-w49$' "Y1 the trace directory is the container's"
has "$T/prof.yml" '^  torch_profiler_with_stack: false$' "Y1 no Python stacks"
check $([ "$(stat -c %a "$T/prof.yml")" = 600 ] && echo 0 || echo 1) "Y1 the file is mode 600"
check $([ "$(head -c "$(wc -c < "$T/src.yml")" "$T/prof.yml" | cmp -s - "$T/src.yml" && echo 0 || echo 1)" = 0 ] && echo 0 || echo 1) "Y1 the source's lines come first, whole"
sha1=$(sha256sum "$T/prof.yml" | cut -c1-64)
S="$T/src.yml" T="$T/prof.yml" bash "$K/w49-yml.sh" > "$T/yml2.out" 2>&1
check $? "Y2 a second call ends with 0"
has "$T/yml2.out" '^exists, left as it is: prof\.yml sha16 ' "Y2 it says the file exists"
check $([ "$(sha256sum "$T/prof.yml" | cut -c1-64)" = "$sha1" ] && echo 0 || echo 1) "Y2 the file is not written again"
S="$T/no-such.yml" T="$T/none.yml" bash "$K/w49-yml.sh" > "$T/yml3.out" 2>&1
check $([ $? = 1 ] && echo 0 || echo 1) "Y3 a missing source: refused"
check $([ -e "$T/none.yml" ] && echo 1 || echo 0) "Y3 nothing made"

# ---- T the trace probe against the stand-in server
printf 'code corpus line one\n%.0s' $(seq 1 40000) > "$T/corpus.txt"
printf 'export QWEN38FN_API_KEY=fixture-value-1\n' > "$T/env"
( export QWEN38FN_API_KEY=fixture-value-1 W49_BASE="http://127.0.0.1:$PORT" W49_CORPUS="$T/corpus.txt" TRACE_S=0.6
  python3 -I "$K/w49-trace.py" "$T/tr" 2 > "$T/trace.out" 2>&1 < /dev/null )
rc=$?
check $([ "$rc" = 0 ] && echo 0 || echo 1) "T1 the probe ends with 0 (rc=$rc)"
check $([ -s "$T/tr/meta.json" ] && echo 0 || echo 1) "T1 meta.json is written"
python3 -I - "$T/tr/meta.json" "$T/ok" <<'P'
import json, sys
m = json.load(open(sys.argv[1])); modes = m["modes"]; good = True
good &= [x["mode"] for x in modes] == ["decode", "storm"]
for x in modes:
    good &= x["start"] == [200, x["start"][1]] and x["stop"][0] == 200
    good &= x["traced"]["spec_decode_num_drafts_total"] > 0 and x["traced"]["iteration_count"] > 0
    good &= x["ms_per_step_under_profiler"] is not None
    good &= x["prefix"].startswith(x["mode"] + "k2-") and " " not in x["prefix"]
good &= modes[1]["storm"]["prompt_tokens"] == 139242 and modes[1]["storm"]["error"] is None
good &= m["decoder_errors"] == {}
open(sys.argv[2], "w").write("ok" if good else "bad " + json.dumps(m)[:600])
P
check $([ "$(cat "$T/ok")" = ok ] && echo 0 || echo 1) "T1 both modes: profiler started and stopped with 200, steps and iterations counted, the storm's tokens read ($(cut -c1-300 "$T/ok"))"
has "$T/trace.out" '^decode: start \(200, ' "T1 the decode line"
has "$T/trace.out" '^storm: under the profiler the prompt took [0-9.]+ s \(139242 tokens\) error=None$' "T1 the storm line"
check $([ "$(/usr/bin/grep -cE '^/start_profile auth=yes' "$T/profile-calls")" = 2 ] && echo 0 || echo 1) "T1 two starts, each with the Authorization header"
check $([ "$(/usr/bin/grep -cE '^/stop_profile auth=yes' "$T/profile-calls")" = 2 ] && echo 0 || echo 1) "T1 two stops"
lacks "$T/trace.out" 'fixture-value-1' "T1 the probe's output has no key"
( export QWEN38FN_API_KEY=fixture-value-1 W49_BASE="http://127.0.0.1:$PORT" W49_CORPUS="$T/corpus.txt" TRACE_S=0.3
  python3 -I "$K/w49-trace.py" "$T/tr2" 2 storm decode > "$T/trace2.out" 2>&1 < /dev/null )
check $? "T2 the modes can be named in another order"
check $([ "$(python3 -I -c 'import json,sys; print(" ".join(x["mode"] for x in json.load(open(sys.argv[1]))["modes"]))' "$T/tr2/meta.json")" = "storm decode" ] && echo 0 || echo 1) "T2 storm, then decode"
( export QWEN38FN_API_KEY=fixture-value-1 W49_BASE="http://127.0.0.1:$PORT"
  python3 -I "$K/w49-trace.py" "$T/tr3" 2 other > "$T/trace3.out" 2>&1 < /dev/null )
check $([ $? = 2 ] && echo 0 || echo 1) "T3 an unknown mode: refused"
( export QWEN38FN_API_KEY=fixture-value-1
  python3 -I "$K/w49-trace.py" > "$T/trace4.out" 2>&1 < /dev/null )
check $([ $? = 2 ] && echo 0 || echo 1) "T4 no arguments: the usage"

# ---- W the wrapper: stubs for curl and docker first on the PATH
mkdir -p "$T/stubs"
printf '#!/bin/bash\necho "${CODE:-200}"\n' > "$T/stubs/curl"
cat > "$T/stubs/docker" <<EOF
#!/bin/bash
case "\$1 \$2 \$3" in
  "inspect -f {{range"*) echo "\${STACK_YML:-/tmp/x/stack.yml} /opt/stack.yml" ;;
  "inspect -f {{.Config.Image}}"*) echo "img:cand started 2026-12-10T21:41:50Z" ;;
  "logs qwen-intel"*) echo "PP transport: NCCL (PP GPUs are not all directly connected)"; echo "api-key: fixture-value-1"; echo "Torch profiling enabled" ;;
  "cp qwen-intel:/root/prof-w49"*) mkdir -p "\$3/inside"; echo '{"traceEvents": []}' > "\$3/inside/rank0.PT.trace.json.gz"; echo "  12.3 ms ncclDevKernel" > "\$3/inside/rank0.cuda_time_total.txt"; echo "cp \$2 -> \$3" ;;
esac
EOF
chmod +x "$T/stubs/curl" "$T/stubs/docker"
cp "$T/src.yml" "$T/stack-plain.yml"
cp "$T/prof.yml" "$T/stack-prof.yml"
runw() {  # $1 = the yml the stub container serves, rest = the environment
  rm -rf "$T/w"; mkdir -p "$T/w"
  ( export QWEN38FN_API_KEY=fixture-value-1 W49_BASE="http://127.0.0.1:$PORT" W49_CORPUS="$T/corpus.txt" TRACE_S=0.3 STACK_YML="$1"; shift
    env PATH="$T/stubs:$PATH" ENV_FILE="$T/env" "$@" bash "$K/w49-trace.sh" "$T/w/out" 2 storm > "$T/w.out" 2>&1 < /dev/null )
}
runw "$T/stack-prof.yml"
check $? "W1 the wrapper ends with 0"
has "$T/w/out/trace.log" 'Z stack: img:cand started 2026-12-10T21:41:50Z; the yml mounted: stack-prof.yml sha16 [0-9a-f]{16}; py-spy-free$' "W1 the log names the stack and the yml's sha16"
has "$T/w/out/trace.log" 'Z   1 PP transport: NCCL \(PP GPUs are not all directly connected\)$' "W1 the key lines of the container's log are kept"
lacks "$T/w/out/trace.log" 'fixture-value-1' "W1 no key value in the log"
has "$T/w/out/trace.log" 'Z w49-trace.py rc=0 :: ' "W1 the probe's line"
has "$T/w/out/trace.log" 'Z docker cp /root/prof-w49 rc=0 :: 2 files, ' "W1 the traces are counted"
check $([ -s "$T/w/out/prof/inside/rank0.PT.trace.json.gz" ] && echo 0 || echo 1) "W1 the traces are copied out of the container"
check $([ "$(/usr/bin/grep -cE '^/start_profile auth=yes' "$T/profile-calls")" = 5 ] && echo 0 || echo 1) "W1 one more profiler start: five with the header in all (two, two, one)"
runw "$T/stack-plain.yml"
check $([ $? = 1 ] && echo 0 || echo 1) "W2 a yml without the profiler block: refused"
has "$T/w/out/trace.log" 'Z ABORT: the mounted yml carries no profiler-config block: /start_profile would be refused$' "W2 the refusal is in the log"
CODE=503 runw "$T/stack-prof.yml"
check $([ $? = 1 ] && echo 0 || echo 1) "W3 nothing serves: refused"
has "$T/w/out/trace.log" 'Z ABORT: nothing serves$' "W3 said so"
runw "$T/stack-prof.yml" PROF_DIR=/root/elsewhere
has "$T/w/out/trace.log" 'Z docker cp /root/elsewhere rc=0' "W4 PROF_DIR names the directory copied"
for f in w49.sh w49-go.sh w49-yml.sh w49-trace.sh w49-post.sh; do bash -n "$K/$f"; check $? "S bash -n $f"; done
/usr/bin/grep -qE 'w49-ready' "$K/w49-go.sh"; check $? "S w49-go.sh makes the ready mark w49.sh go reads"
/usr/bin/grep -qE '\-f "\$W/w49-ready"' "$K/w49.sh"; check $? "S w49.sh go needs that mark"
/usr/bin/grep -qE 'guard49\.on' "$K/w49.sh"; check $? "S w49.sh's guard has its own names"
echo "w49-mock-test: $ok ok, $bad failed"
[ "$bad" = 0 ]
