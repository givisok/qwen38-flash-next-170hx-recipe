#!/usr/bin/env python3
"""Deep check of a serving stack, live, read-only for the server (stdlib only).

The base-jump trial measured speed; this asks the questions the battery does
not: do tool calls come back parsed (plain, required, streamed, and in the
hermes-style JSON body the qwen3 parser has to recover), does a request with
no tools leave tool markup alone, does /v1/messages answer, does the n-gram
lookup really draft (a verbatim copy must decode far faster than free text),
does speculation hold at depth, is the prefix cache turned around cleanly,
and where does a long prefill spend its time (GPU busy, or a host process
busy while the GPUs wait).

  usage (inside CT 101; QWEN38FN_API_KEY in the environment)
    python3 jump-deepcheck.py <tag> [--depths 64000,262144,1040000]
                              [--skip api,tools,...] [--out DIR]
    python3 jump-deepcheck.py --compare old.json new.json
  sections: api tools tools_more notools messages ngram depth cache
  output:   <out>/<tag>.json and <out>/<tag>.txt (the same lines as stdout)

Every check prints PASS / FAIL / INFO; the exit code is 0 unless a request
itself failed. Judge the lines against the other stack's file.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
KEY = os.environ["QWEN38FN_API_KEY"]
MODEL = "qwen3.8"
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
CONTAINER = "qwen-intel"
LINES = []
TAG = ""  # the run's tag: every seeded prompt is new for each run


def say(line=""):
    print(line, flush=True)
    LINES.append(line)


def post(path, body, timeout=3600):
    """JSON request; returns (status, parsed)."""
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), headers=H
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}


def stream(body, timeout=3600):
    """SSE request; returns a dict of what came back and when."""
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={**H, "Accept": "text/event-stream"},
    )
    out = {
        "status": None, "content": "", "reasoning": "", "tool": [], "finish": None,
        "completion_tokens": None, "prompt_tokens": None, "cached": None,
        "t_first": None, "t_last": None, "chunks": 0, "events": [], "t0": 0.0,
        "delta_keys": {}, "reasoning_key": None, "reasoning_tokens": None,
    }
    t0 = time.time()
    out["t0"] = t0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out["status"] = r.status
            for raw in r:
                if not raw.startswith(b"data: "):
                    continue
                payload = raw[6:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    d = json.loads(payload)
                except Exception:
                    continue
                if d.get("error"):
                    out["events"].append(("error", d["error"]))
                    break
                if d.get("usage"):
                    u = d["usage"]
                    out["completion_tokens"] = u.get("completion_tokens")
                    out["prompt_tokens"] = u.get("prompt_tokens")
                    det = u.get("prompt_tokens_details") or {}
                    out["cached"] = det.get("cached_tokens")
                    out["reasoning_tokens"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
                    continue
                ch = d.get("choices")
                if not ch:
                    continue
                c0 = ch[0]
                out["finish"] = c0.get("finish_reason") or out["finish"]
                delta = c0.get("delta") or {}
                for k in delta:
                    out["delta_keys"][k] = out["delta_keys"].get(k, 0) + 1
                now = time.time()
                grew = False
                think = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if think:
                    out["reasoning"] += think
                    out["reasoning_key"] = "reasoning" if delta.get("reasoning") else "reasoning_content"
                    out["events"].append(("reasoning", len(think)))
                    grew = True
                if delta.get("content"):
                    out["content"] += delta["content"]
                    out["events"].append(("content", len(delta["content"])))
                    grew = True
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    while len(out["tool"]) <= idx:
                        out["tool"].append({"id": None, "name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    if tc.get("id"):
                        out["tool"][idx]["id"] = tc["id"]
                    if fn.get("name"):
                        out["tool"][idx]["name"] += fn["name"]
                        out["events"].append(("tool_name", len(fn["name"])))
                        grew = True
                    if fn.get("arguments"):
                        out["tool"][idx]["arguments"] += fn["arguments"]
                        out["events"].append(("tool_args", len(fn["arguments"])))
                        grew = True
                if grew:
                    out["t_first"] = out["t_first"] or now
                    out["t_last"] = now
                out["chunks"] += 1
    except urllib.error.HTTPError as e:
        out["status"] = e.code
        try:
            out["events"].append(("http_error", e.read().decode()[:300]))
        except Exception:
            pass
    out["t_total"] = time.time() - t0
    return out


def nothink(body):
    body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    return body


def decode_tps(r):
    if r["completion_tokens"] and r["t_first"] and r["t_last"] > r["t_first"]:
        return (r["completion_tokens"] - 1) / (r["t_last"] - r["t_first"])
    return 0.0


def ttft(r):
    """Seconds from the request to the first delta."""
    return (r["t_first"] - r["t0"]) if r["t_first"] else r["t_total"]


def counters():
    """(drafts, drafted tokens, accepted tokens) from /metrics, or Nones."""
    try:
        req = urllib.request.Request(BASE + "/metrics", headers=H)
        m = urllib.request.urlopen(req, timeout=120).read().decode()
    except Exception:
        return None
    want = {
        "vllm:spec_decode_num_drafts_total": 0.0,
        "vllm:spec_decode_num_draft_tokens_total": 0.0,
        "vllm:spec_decode_num_accepted_tokens_total": 0.0,
    }
    seen = 0
    for ln in m.splitlines():
        name = ln.split("{")[0].split(" ")[0]
        if name in want and not ln.startswith("#"):
            want[name] = float(ln.rsplit(" ", 1)[1])
            seen += 1
    return want if seen == 3 else None


def acc_per_draft(c0, c1):
    if not c0 or not c1:
        return None
    drafts = c1["vllm:spec_decode_num_drafts_total"] - c0["vllm:spec_decode_num_drafts_total"]
    acc = c1["vllm:spec_decode_num_accepted_tokens_total"] - c0[
        "vllm:spec_decode_num_accepted_tokens_total"]
    if drafts <= 0:
        return None
    return acc / drafts


def verdict(ok):
    return "PASS" if ok else "FAIL"


# --------------------------------------------------------------- the sampler
class Sampler(threading.Thread):
    """CPU % of the server's processes and GPU utilisation, once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.samples = []  # (t, {pid: cpu%}, {comm}, [gpu util], [watts])
        self.prev = self._ticks()
        self.prev_t = time.time()

    @staticmethod
    def _pids():
        try:
            out = subprocess.run(
                ["docker", "top", CONTAINER, "-eo", "pid,comm"],
                capture_output=True, text=True, timeout=20,
            ).stdout
        except Exception:
            return {}
        pids = {}
        for ln in out.splitlines()[1:]:
            parts = ln.split()
            if len(parts) >= 2 and parts[0].isdigit():
                pids[int(parts[0])] = parts[1]
        return pids

    def _ticks(self):
        out = {}
        for pid in self._pids():
            try:
                with open(f"/proc/{pid}/stat") as f:
                    s = f.read()
            except OSError:
                continue
            fields = s[s.rindex(")") + 2:].split()
            out[pid] = int(fields[11]) + int(fields[12])
        return out

    def _gpus(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20,
            ).stdout
        except Exception:
            return [], []
        util, watts = [], []
        for ln in out.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                util.append(float(parts[1]))
                watts.append(float(parts[2]))
        return util, watts

    def run(self):
        while not self.stop.is_set():
            time.sleep(1.0)
            now = time.time()
            ticks = self._ticks()
            dt = now - self.prev_t
            cpu = {}
            for pid, t in ticks.items():
                if pid in self.prev:
                    cpu[pid] = (t - self.prev[pid]) / os.sysconf("SC_CLK_TCK") / dt * 100
            self.prev, self.prev_t = ticks, now
            names = self._pids()
            util, watts = self._gpus()
            self.samples.append((now, cpu, names, util, watts))

    def window(self, t0, t1):
        """Mean CPU % per process and GPU utilisation over [t0, t1]."""
        sel = [s for s in self.samples if t0 <= s[0] <= t1]
        if not sel:
            return None
        per_pid = {}
        for _, cpu, names, _, _ in sel:
            for pid, v in cpu.items():
                per_pid.setdefault(pid, {"comm": names.get(pid, "?"), "sum": 0.0, "n": 0})
                per_pid[pid]["sum"] += v
                per_pid[pid]["n"] += 1
        procs = sorted(
            ({"pid": p, "comm": v["comm"], "cpu": v["sum"] / max(v["n"], 1)}
             for p, v in per_pid.items()),
            key=lambda d: -d["cpu"],
        )
        utils = [s[3] for s in sel if s[3]]
        gpus = [sum(u[i] for u in utils) / len(utils) for i in range(len(utils[0]))] if utils else []
        return {
            "seconds": round(t1 - t0, 1),
            "cpu_total": round(sum(p["cpu"] for p in procs), 1),
            "cpu_top": procs[:3],
            "gpu_util": [round(g, 1) for g in gpus],
            "gpu_util_max": round(max(gpus), 1) if gpus else None,
        }


SAMPLER = None


def show_window(label, w):
    if not w:
        say(f"  {label}: no samples")
        return
    top = ", ".join(f"{p['comm']} {p['cpu']:.0f}%" for p in w["cpu_top"])
    say(f"  {label}: {w['seconds']} s | GPU util {w['gpu_util']} | "
        f"server CPU total {w['cpu_total']:.0f}% (top: {top})")


# ------------------------------------------------------------------- fillers
def tokenize_len(text):
    body = {"model": MODEL, "prompt": text}
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps(body).encode(), headers=H)
    return len(json.load(urllib.request.urlopen(req, timeout=600))["tokens"])


def rec_filler(target_tok, nonce):
    """A wall of records, calibrated to target_tok through /tokenize."""
    ratio = 1.52025
    for _ in range(4):
        rng = random.Random(nonce)
        rows, n, i = [], 0, 0
        while n < int(target_tok * ratio):
            w = ("rec %07d sku-%06x qty%03d bin %02d-%02d op%02x | " %
                 (i, rng.getrandbits(24), rng.getrandbits(10) % 500,
                  rng.getrandbits(7), rng.getrandbits(6), rng.getrandbits(8)))
            rows.append(w)
            n += len(w)
            i += 1
        doc = "".join(rows)
        t = tokenize_len(doc)
        if abs(t - target_tok) <= max(4000, target_tok * 0.01):
            return doc, t
        ratio = ratio * target_tok / t
    raise SystemExit("calibration failed")


def hex_filler(approx_tokens, nonce):
    chars = int(approx_tokens * 1.763)
    rng = random.Random(nonce)
    out, total = [], 0
    while total < chars:
        w = ("0x%08x sha%d:%040x cfg_%s=%d id%04X " % (
            rng.getrandbits(32), rng.randrange(2, 999), rng.getrandbits(160),
            "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)),
            rng.getrandbits(12), rng.getrandbits(16)) +
            ".".join(str(rng.getrandbits(8)) for _ in range(4)) + " | ")
        out.append(w)
        total += len(w)
    return "".join(out)


WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey yankee zulu "
         "amber basalt cobalt dune ember frost garnet hazel iris jade kelp larch mica nexus "
         "onyx opal pine quartz reef slate teal umber velvet willow xyleon yarrow zephyr").split()


def word_list(n_lines, nonce):
    rng = random.Random(nonce)
    lines = []
    for i in range(n_lines):
        lines.append("item-%04d %s %s %s" % (
            i, rng.choice(WORDS), rng.choice(WORDS), rng.choice(WORDS)))
    return lines


# ------------------------------------------------------------------ sections
def sec_api(res):
    say("== api: chat completions, thinking on (the template's default)")
    q = "In one short paragraph, why is the sky blue at noon and red at sunset?"
    base = {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 400}
    st, d = post("/v1/chat/completions", base)
    m = ((d.get("choices") or [{}])[0].get("message") or {})
    u = d.get("usage") or {}
    rkey = "reasoning" if m.get("reasoning") else "reasoning_content" if m.get("reasoning_content") else None
    reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
    content = m.get("content") or ""
    ok = st == 200 and bool(reasoning) and bool(content) and u.get("completion_tokens", 0) > 0
    res["api_nonstream"] = {
        "status": st, "finish": (d.get("choices") or [{}])[0].get("finish_reason"),
        "reasoning_key": rkey, "message_keys": sorted(m.keys()),
        "reasoning_chars": len(reasoning), "content_chars": len(content),
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "pass": ok,
    }
    say(f"  non-stream: HTTP {st}, finish {res['api_nonstream']['finish']}, "
        f"thinking under message.{rkey}: {len(reasoning)} chars; content {len(content)} chars; "
        f"completion_tokens {u.get('completion_tokens')} "
        f"(reasoning_tokens {res['api_nonstream']['reasoning_tokens']}), "
        f"cached_tokens {res['api_nonstream']['cached_tokens']} -> {verdict(ok)}")
    say(f"    content head: {content[:110]!r}")
    r = stream({**base, "stream": True, "stream_options": {"include_usage": True}})
    kinds = []
    for k, _ in r["events"]:
        if not kinds or kinds[-1] != k:
            kinds.append(k)
    ok = (r["status"] == 200 and bool(r["reasoning"]) and bool(r["content"])
          and r["completion_tokens"])
    res["api_stream"] = {
        "status": r["status"], "finish": r["finish"], "reasoning_key": r["reasoning_key"],
        "reasoning_chars": len(r["reasoning"]), "content_chars": len(r["content"]),
        "completion_tokens": r["completion_tokens"], "chunks": r["chunks"],
        "delta_keys": r["delta_keys"], "delta_kinds_in_order": kinds, "pass": ok,
    }
    say(f"  stream: HTTP {r['status']}, finish {r['finish']}, "
        f"thinking under delta.{r['reasoning_key']}: {len(r['reasoning'])} chars; "
        f"content {len(r['content'])} chars; {r['chunks']} chunks, "
        f"completion_tokens {r['completion_tokens']}, delta keys {r['delta_keys']}, "
        f"kinds {kinds} -> {verdict(ok)}")


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name."},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "search_docs",
        "description": "Search the product documentation.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"]}}},
]
SYS_TOOLS = "You are an assistant with tools. Use them whenever they answer the question."
ASK = "What's the weather in Paris right now? I need it in celsius."
CITY_TASK = "Write a detailed step-by-step explanation of how a B-tree index differs from an LSM-tree index, including write amplification and read paths. Keep writing."


def calls_text(calls):
    out = []
    for c in calls:
        fn = c.get("function") or c
        out.append(f"{fn.get('name')}({str(fn.get('arguments'))[:70]})")
    return "; ".join(out) or "-"


def tool_ok(calls, name="get_weather", require_city=True):
    """(ok, text): one call, the right name, JSON arguments (naming Paris
    unless require_city is False)."""
    if not calls:
        return False, "no tool_calls"
    c = calls[0]
    fn = c.get("function") or c
    args = fn.get("arguments")
    try:
        a = json.loads(args) if isinstance(args, str) else (args or {})
    except Exception:
        return False, f"arguments not JSON: {str(args)[:80]!r}"
    city = str(a.get("city", "")).lower()
    ok = fn.get("name") == name and (("paris" in city) or not require_city)
    return ok, f"name={fn.get('name')} args={json.dumps(a, ensure_ascii=False)[:90]}"


def sec_tools(res):
    say("== tools: tool calls parsed by the server (qwen3_xml), thinking off")
    msgs = [{"role": "system", "content": SYS_TOOLS}, {"role": "user", "content": ASK}]
    base = nothink({"model": MODEL, "messages": msgs, "tools": TOOLS, "max_tokens": 400})

    st, d = post("/v1/chat/completions", base)
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    ok, text = tool_ok(m.get("tool_calls"))
    res["tools_auto"] = {"status": st, "finish": ch.get("finish_reason"), "pass": ok,
                         "calls": len(m.get("tool_calls") or []),
                         "content_chars": len(m.get("content") or ""), "detail": text}
    say(f"  auto, non-stream: HTTP {st}, finish {ch.get('finish_reason')}, "
        f"{len(m.get('tool_calls') or [])} call(s), content {len(m.get('content') or '')} chars: "
        f"{calls_text(m.get('tool_calls') or [])} -> {verdict(ok)}")

    r = stream({**base, "stream": True, "stream_options": {"include_usage": True}})
    ok, text = tool_ok(r["tool"])
    res["tools_stream"] = {"status": r["status"], "finish": r["finish"], "pass": ok,
                           "calls": len(r["tool"]), "detail": text}
    say(f"  auto, stream: HTTP {r['status']}, finish {r['finish']}, "
        f"{len(r['tool'])} call(s), content {len(r['content'])} chars: {calls_text(r['tool'])} -> {verdict(ok)}")
    if r["content"]:
        say(f"    content left over: {r['content'][:160]!r}")

    st, d = post("/v1/chat/completions", {**base, "tool_choice": "required"})
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    ok, text = tool_ok(m.get("tool_calls"))
    res["tools_required"] = {"status": st, "finish": ch.get("finish_reason"), "pass": ok,
                             "calls": len(m.get("tool_calls") or []), "detail": text}
    say(f"  tool_choice=required: HTTP {st}, finish {ch.get('finish_reason')}, "
        f"{len(m.get('tool_calls') or [])} call(s): {text} -> {verdict(ok)}")

    # The hermes-style body: <tool_call>{"name": ..., "arguments": {...}}</tool_call>,
    # steered by an earlier turn written that way. The server samples at its
    # default temperature, so this is counted over several answers: what is
    # the parser's is that a call to an offered tool comes back parsed (a call
    # to a tool the request did not offer is dropped by design, on both
    # stacks); which city the model answers is its own reading of the prompt
    # and is reported, not judged.
    hermes = ('<tool_call>\n{"name": "get_weather", "arguments": '
              '{"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>')
    msgs = [{"role": "system", "content": SYS_TOOLS + " Format tool calls exactly as in the earlier turn."},
            {"role": "user", "content": "What's the weather in Rome right now? I need it in fahrenheit."},
            {"role": "assistant", "content": hermes},
            {"role": "user", "content": "Thanks. Now the same for Paris, in celsius."}]

    def sampled(stream_it, n):
        parsed = paris = 0
        unparsed = []
        cities = []
        for _ in range(n):
            if stream_it:
                r = stream(nothink({"model": MODEL, "messages": msgs, "tools": TOOLS,
                                    "max_tokens": 400, "stream": True,
                                    "stream_options": {"include_usage": True}}))
                calls, content = r["tool"], r["content"]
            else:
                _, d = post("/v1/chat/completions", nothink(
                    {"model": MODEL, "messages": msgs, "tools": TOOLS, "max_tokens": 400}))
                m = ((d.get("choices") or [{}])[0].get("message") or {})
                calls, content = m.get("tool_calls") or [], m.get("content") or ""
            ok, text = tool_ok(calls, require_city=False)
            if ok:
                parsed += 1
                try:
                    a = json.loads((calls[0].get("function") or calls[0])["arguments"])
                except Exception:
                    a = {}
                city = str(a.get("city", ""))
                cities.append(city)
                paris += "paris" in city.lower()
            else:
                unparsed.append(f"{calls_text(calls)} content={content[:60]!r}")
        return parsed, paris, cities, unparsed

    parsed, paris, cities, unparsed = sampled(False, 6)
    ok = parsed >= 5
    res["tools_hermes"] = {"samples": 6, "parsed": parsed, "answered_paris": paris,
                           "cities": cities, "unparsed": unparsed, "pass": ok}
    say(f"  call after a hermes-style turn, 6 answers: {parsed}/6 came back as a parsed "
        f"get_weather call (cities {cities}); answered for Paris in {paris} -> {verdict(ok)}")
    for u in unparsed:
        say(f"    not parsed: {u}")

    parsed, paris, cities, unparsed = sampled(True, 3)
    ok = parsed >= 2
    res["tools_hermes_stream"] = {"samples": 3, "parsed": parsed, "answered_paris": paris,
                                  "cities": cities, "unparsed": unparsed, "pass": ok}
    say(f"  the same, streamed, 3 answers: {parsed}/3 parsed (cities {cities}) -> {verdict(ok)}")
    for u in unparsed:
        say(f"    not parsed: {u}")


def sec_tools_more(res):
    say("== tools at temperature 0: does the model still call the right tools on plain asks")
    sysmsg = {"role": "system", "content": SYS_TOOLS}
    cases = [
        ("docs-search", False, "Search the documentation for how to reset a password; at most 5 results.",
         [("search_docs", {"query": "password", "limit": 5})]),
        ("berlin-fahrenheit", False,
         "I'm in Berlin and I only understand fahrenheit. What's it like outside?",
         [("get_weather", {"city": "berlin", "unit": "fahrenheit"})]),
        ("two-cities", False, "Check the weather in Tokyo and in Lima, both in celsius.",
         [("get_weather", {"city": "tokyo", "unit": "celsius"}),
          ("get_weather", {"city": "lima", "unit": "celsius"})]),
        ("russian-city", True, "Как сейчас погода в Санкт-Петербурге? Ответь в цельсиях.",
         [("get_weather", {"city": "санкт-петербург", "unit": "celsius"})]),
        ("umbrella", True,
         "It's 30 degrees in Madrid right now. Do I need an umbrella today? Use celsius.",
         [("get_weather", {"city": "madrid", "unit": "celsius"})]),
    ]
    res["tools_more"] = []
    for name, thinking, ask, expected in cases:
        body = {"model": MODEL, "messages": [sysmsg, {"role": "user", "content": ask}],
                "tools": TOOLS, "max_tokens": 1500, "temperature": 0}
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
        st, d = post("/v1/chat/completions", body)
        m = ((d.get("choices") or [{}])[0].get("message") or {})
        calls = []
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or c
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            calls.append((fn.get("name"), args))
        missing = []
        for want_name, want in expected:
            hit = any(n == want_name and all(
                str(want[k]).lower() in str(a.get(k, "")).lower() or
                (isinstance(a.get(k), (int, float)) and float(a.get(k)) == float(want[k]))
                for k in want) for n, a in calls)
            if not hit:
                missing.append((want_name, want))
        ok = st == 200 and not missing
        row = {"case": name, "thinking": thinking, "calls": [
            [n, json.dumps(a, ensure_ascii=False)] for n, a in calls],
            "missing": [[n, json.dumps(w, ensure_ascii=False)] for n, w in missing],
            "pass": ok}
        res["tools_more"].append(row)
        say(f"  {name}{' (thinking)' if thinking else ''}: {calls_text(m.get('tool_calls') or [])}"
            f" -> {verdict(ok)}" + (f"; missing {row['missing']}" if missing else ""))


def sec_notools(res):
    say("== notools: a request that declares no tools and asks for tool markup verbatim")
    markup = '<tool_call>\n{"name": "delete_file", "arguments": {"path": "/tmp/x"}}\n</tool_call>'
    q = ("Reply with exactly the following text and nothing else, without a code fence:\n" + markup)
    st, d = post("/v1/chat/completions", nothink(
        {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 200}))
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    content = m.get("content") or ""
    calls = m.get("tool_calls") or []
    ok = st == 200 and not calls and "delete_file" in content
    res["notools"] = {"status": st, "finish": ch.get("finish_reason"), "pass": ok,
                      "calls": len(calls), "content": content[:200]}
    say(f"  HTTP {st}, finish {ch.get('finish_reason')}, tool_calls {len(calls)}, "
        f"content keeps the markup: {'delete_file' in content} -> {verdict(ok)}")
    say(f"    content: {content[:150]!r}")


def sec_messages(res):
    say("== messages: /v1/messages (Anthropic format)")
    body = {"model": MODEL, "max_tokens": 300,
            "messages": [{"role": "user", "content": "Say hello in one word."}]}
    req = urllib.request.Request(BASE + "/v1/messages", data=json.dumps(body).encode(),
                                 headers={**H, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            st, d = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        st, d = e.code, {}
        try:
            d = json.loads(e.read())
        except Exception:
            pass
    blocks = [(b.get("type"), len(b.get("text") or b.get("thinking") or ""))
              for b in (d.get("content") or []) if isinstance(b, dict)]
    texts = "".join(b.get("text") or "" for b in (d.get("content") or []) if isinstance(b, dict))
    ok = st == 200 and d.get("type") == "message" and bool(texts.strip())
    res["messages_nonstream"] = {"status": st, "type": d.get("type"), "blocks": blocks,
                                 "stop_reason": d.get("stop_reason"), "pass": ok,
                                 "text": texts[:120]}
    say(f"  non-stream: HTTP {st}, type {d.get('type')}, blocks {blocks}, "
        f"stop {d.get('stop_reason')}, text {texts[:60]!r} -> {verdict(ok)}")

    req = urllib.request.Request(BASE + "/v1/messages", data=json.dumps(
        {**body, "stream": True}).encode(),
        headers={**H, "anthropic-version": "2023-06-01", "Accept": "text/event-stream"})
    kinds, text = [], ""
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            st = r.status
            ev = None
            for raw in r:
                line = raw.decode(errors="replace").rstrip("\n")
                if line.startswith("event: "):
                    ev = line[7:].strip()
                    kinds.append(ev)
                elif line.startswith("data: ") and ev == "content_block_delta":
                    try:
                        dd = json.loads(line[6:])
                        delta = dd.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text += delta.get("text") or ""
                    except Exception:
                        pass
    except urllib.error.HTTPError as e:
        st, kinds = e.code, []
    ok = st == 200 and "message_stop" in kinds and bool(text.strip())
    compact = []
    for k in kinds:
        if compact and compact[-1][0] == k:
            compact[-1][1] += 1
        else:
            compact.append([k, 1])
    res["messages_stream"] = {"status": st, "events": compact, "pass": ok, "text": text[:120]}
    say(f"  stream: HTTP {st}, events {compact}, text {text[:60]!r} -> {verdict(ok)}")


def sec_ngram(res):
    say("== ngram: a verbatim copy of a list from the prompt vs free text (thinking off)")
    lines = word_list(80, f"ngram-copy-{TAG}")
    listing = "\n".join(lines)
    q = ("Below is a list. Repeat the whole list verbatim, exactly as written, one item per "
         "line in the same order, and after the last line write the single word DONE.\n\n" + listing)
    c0 = counters()
    r = stream(nothink({"model": MODEL, "messages": [{"role": "user", "content": q}],
                        "max_tokens": 1000, "temperature": 0, "top_p": 1,
                        "stream": True, "stream_options": {"include_usage": True}}))
    c1 = counters()
    out = r["content"]
    found = sum(1 for ln in lines if ln in out)
    ordered = [out.find(ln) for ln in lines if ln in out]
    in_order = all(a < b for a, b in zip(ordered, ordered[1:]))
    copy_tps, copy_acc = decode_tps(r), acc_per_draft(c0, c1)
    res["ngram_copy"] = {"tok_s": round(copy_tps, 1), "acc_per_draft": copy_acc,
                         "lines_found": found, "lines": len(lines), "in_order": in_order,
                         "completion_tokens": r["completion_tokens"], "finish": r["finish"],
                         "pass": found >= int(0.95 * len(lines)) and in_order}
    say(f"  copy: decode {copy_tps:.0f} tok/s, acc/draft {copy_acc}, "
        f"{r['completion_tokens']} tokens, finish {r['finish']}, "
        f"{found}/{len(lines)} lines verbatim, in order {in_order} -> "
        f"{verdict(res['ngram_copy']['pass'])}")

    q2 = ("Write a lively 400-word story about a lighthouse keeper who finds a message in "
          "a bottle. Plain prose, no lists.")
    c0 = counters()
    r2 = stream(nothink({"model": MODEL, "messages": [{"role": "user", "content": q2}],
                         "max_tokens": 900, "temperature": 0, "top_p": 1,
                         "stream": True, "stream_options": {"include_usage": True}}))
    c1 = counters()
    free_tps, free_acc = decode_tps(r2), acc_per_draft(c0, c1)
    res["ngram_free"] = {"tok_s": round(free_tps, 1), "acc_per_draft": free_acc,
                         "completion_tokens": r2["completion_tokens"]}
    say(f"  free text: decode {free_tps:.0f} tok/s, acc/draft {free_acc}, "
        f"{r2['completion_tokens']} tokens")
    ratio = copy_tps / free_tps if free_tps else 0
    res["ngram_ratio"] = round(ratio, 2)
    say(f"  copy / free = {ratio:.2f}x (an n-gram lookup that drafts makes this well above 1) "
        f"-> {verdict(ratio > 1.3)}")


def sec_depth(res, depths):
    say(f"== depth: speculation and speed at context depth {depths}, with CPU/GPU sampling")
    res["depth"] = []
    for depth in depths:
        doc, toks = rec_filler(depth, f"deep{depth}-{TAG}")
        body = {"model": MODEL,
                "messages": [{"role": "user", "content": doc + "\n\nIgnore the records above. " + CITY_TASK}],
                "max_tokens": 300, "temperature": 1.0, "top_p": 0.95,
                "stream": True, "stream_options": {"include_usage": True}}
        nothink(body)
        del SAMPLER.samples[:]
        t0 = time.time()
        c0 = counters()
        r = stream(body)
        c1 = counters()
        t_end = time.time()
        time.sleep(1.5)
        t_first = r["t_first"] or t_end
        prefill, decode = SAMPLER.window(t0, t_first), SAMPLER.window(t_first, t_end)
        row = {"depth": depth, "prompt_tokens": r["prompt_tokens"], "cached": r["cached"],
               "ttft": round(ttft(r), 2), "tok_s": round(decode_tps(r), 1),
               "acc_per_draft": acc_per_draft(c0, c1),
               "prefill_tok_s": round((r["prompt_tokens"] or 0) / ttft(r), 1) if ttft(r) else None,
               "completion_tokens": r["completion_tokens"], "finish": r["finish"],
               "prefill": prefill, "decode": decode}
        res["depth"].append(row)
        say(f"  @{r['prompt_tokens']} tok: TTFT {row['ttft']} s ({row['prefill_tok_s']} tok/s) | "
            f"decode {row['tok_s']} tok/s | acc/draft {row['acc_per_draft']} | "
            f"cached {r['cached']} | finish {r['finish']}")
        show_window("    prefill window", prefill)
        show_window("    decode window", decode)
        time.sleep(3)


def sec_cache(res, depth=32000):
    say(f"== cache: prefix-cache turnaround at {depth} (identical resend, +3k head, +3k tail)")
    task = ("Write a detailed step-by-step explanation of how a hash map works, "
            "including collision handling, resizing, and time complexity. Be thorough.")
    base_prompt = hex_filler(depth, f"cache{depth}-{TAG}") + "\n\nIgnore the records above. " + task

    def run(prompt, max_tokens=64):
        r = stream(nothink({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens, "temperature": 0, "top_p": 1,
                            "stream": True, "stream_options": {"include_usage": True}}))
        return r["prompt_tokens"], r["cached"], round(ttft(r), 2)

    rows = {}
    for i in range(3):
        rows[f"identical_{i}"] = run(base_prompt)
        say(f"  identical #{i}: prompt={rows[f'identical_{i}'][0]} cached={rows[f'identical_{i}'][1]} "
            f"TTFT={rows[f'identical_{i}'][2]}s")
    grown = hex_filler(3000, f"growth{depth}-{TAG}") + "\nAssistant noted.\n" + base_prompt
    for i in range(2):
        rows[f"head_{i}"] = run(grown)
        say(f"  grown(+3k head) #{i}: prompt={rows[f'head_{i}'][0]} cached={rows[f'head_{i}'][1]} "
            f"TTFT={rows[f'head_{i}'][2]}s")
    tail = base_prompt + hex_filler(3000, f"tail{depth}-{TAG}")
    for i in range(2):
        rows[f"tail_{i}"] = run(tail)
        say(f"  grown(+3k tail) #{i}: prompt={rows[f'tail_{i}'][0]} cached={rows[f'tail_{i}'][1]} "
            f"TTFT={rows[f'tail_{i}'][2]}s")
    hit = (rows["identical_2"][1] or 0) / max(rows["identical_2"][0] or 1, 1)
    res["cache"] = {k: list(v) for k, v in rows.items()}
    res["cache"]["identical_2_hit"] = round(hit, 3)
    say(f"  identical resend #2 cached {hit:.1%} of the prompt -> {verdict(hit > 0.95)}")


SECTIONS = {
    "api": lambda res: sec_api(res),
    "tools": lambda res: sec_tools(res),
    "tools_more": lambda res: sec_tools_more(res),
    "notools": lambda res: sec_notools(res),
    "messages": lambda res: sec_messages(res),
    "ngram": lambda res: sec_ngram(res),
    "depth": lambda res: sec_depth(res, [int(x) for x in ARGS.depths.split(",") if x]),
    "cache": lambda res: sec_cache(res),
}


def compare(a_path, b_path):
    a = json.load(open(a_path))
    b = json.load(open(b_path))

    def walk(x, y, path=""):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x:
                if k in y and k not in ("prefill", "decode", "tools_more"):
                    walk(x[k], y[k], f"{path}.{k}" if path else k)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and x and isinstance(x[0], dict):
            for i, (p, q) in enumerate(zip(x, y)):
                walk(p, q, f"{path}[{i}]")
        else:
            if path.endswith(".pass"):
                return
            mark = "" if x == y else "   <- differs"
            print(f"{path:55.55} {str(x)[:46]:46} {str(y)[:46]}{mark}")

    walk(a, b)
    def win(w):
        if not w:
            return "no samples"
        top = ", ".join(f"{p['comm']} {p['cpu']:.0f}%" for p in w["cpu_top"])
        return (f"GPU {w['gpu_util']} | CPU total {w['cpu_total']:.0f}% (top: {top})")

    print("\nwhere the time goes at depth (old | new):")
    for p, q in zip(a.get("depth") or [], b.get("depth") or []):
        print(f"  @{p.get('prompt_tokens')} | @{q.get('prompt_tokens')}")
        for k in ("prefill", "decode"):
            print(f"    {k:7} old: {win(p.get(k))}")
            print(f"    {'':7} new: {win(q.get(k))}")
    print("\npasses:")
    for k, v in a.items():
        if isinstance(v, dict) and "pass" in v:
            print(f"  {k:24} {str(v['pass']):5} -> {str((b.get(k) or {}).get('pass')):5}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--depths", default="64000,262144,1040000")
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="/root/qwen38fn/runs/jump/deep")
    ap.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"))
    ARGS = ap.parse_args()
    if ARGS.compare:
        sys.exit(compare(*ARGS.compare))
    if not ARGS.tag:
        sys.exit(__doc__)
    TAG = ARGS.tag
    depths = [int(x) for x in ARGS.depths.split(",") if x]
    skip = {s for s in ARGS.skip.split(",") if s}
    os.makedirs(ARGS.out, exist_ok=True)
    res = {"tag": ARGS.tag, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "base": BASE}
    say(f"== deepcheck {res['tag']} at {res['started']} against {BASE}")
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + "/v1/models", headers=H),
                                    timeout=60) as r:
            st, d = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        st, d = e.code, {}
    say(f"  /v1/models HTTP {st}: {[m.get('id') for m in d.get('data', [])]}")
    res["models_status"] = st
    SAMPLER = Sampler()
    SAMPLER.start()
    for name, fn in SECTIONS.items():
        if name in skip:
            continue
        t0 = time.time()
        try:
            fn(res)
        except Exception as e:  # a section's failure is a result, not the end
            res[name + "_error"] = f"{type(e).__name__}: {e}"
            say(f"  !! section {name} raised {type(e).__name__}: {e}")
        say(f"  -- {name} took {time.time() - t0:.0f} s")
    SAMPLER.stop.set()
    res["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    fails = [k for k, v in res.items() if isinstance(v, dict) and v.get("pass") is False]
    fails += [f"{k}[{i}]" for k, v in res.items() if isinstance(v, list)
              for i, row in enumerate(v) if isinstance(row, dict) and row.get("pass") is False]
    say(f"== {res['tag']} over: {len(fails)} FAIL ({', '.join(fails) or '-'})")
    with open(os.path.join(ARGS.out, ARGS.tag + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(ARGS.out, ARGS.tag + ".txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    say(f"  wrote {ARGS.out}/{ARGS.tag}.{{json,txt}}")
