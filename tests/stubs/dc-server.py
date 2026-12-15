#!/usr/bin/env python3
"""dc-server.py <port> - a stub of the serving API for decode-consistency.py,
speaking the formats the real server answered with on 2026-12-15 (read raw
before this was written): /tokenize; /v1/completions with logprobs (tokens as
"token_id:N" when return_tokens_as_token_ids, token_logprobs, top_logprobs as
{token: float}) and with prompt_logprobs (a list, the first entry None, then
{the id as a decimal string: {logprob, rank, decoded_token}}); usage with
prompt_tokens_details.cached_tokens.

The model behind the stub is deterministic: g(pos, tok) is the teacher-forced
logprob of tok at pos, and the canonical prompt is ids[i] = 100 + i % 50, so
the token after any prefix is known. What is planted, to be found by the
probe and by its test (tests/dcprobe-mock-test.sh):
  - as decoded, token 2 of every continuation is 0.5 lower than teacher-forced
  - every position with pos % 50 == 20 has another token (77) on top when
    teacher-forced: an argmax flip
  - a reading whose prefill chunk is 5 modulo 16 tokens is 1.0 lower than the
    full prefill
  - with STUB_B in the environment (a second "server"): the decoded
    continuations are 0.2 lower, they leave the first server's path at token
    5 (ids 2000 + j), and chunk readings of size 9 modulo 16 are 2.0 lower
The prefix cache is modelled as the rig showed it: a request makes the
complete 16-token units before the one holding its last prompt token
matchable, and a later request is served every leading unit the cache holds.
"""
import hashlib
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

UNIT = 16
B = bool(os.environ.get("STUB_B"))
FILLED = set()
LOCK = threading.Lock()


def g(pos, tok):
    return -((pos * 7 + tok) % 13) / 10 - 0.001


def nxt(p):
    """the canonical token after the prefix p"""
    return 100 if p[-1] >= 900 else 100 + ((p[-1] - 100 + 1) % 50)


def cache(p):
    """the tokens a request on p is served from the cache; then p's units go in.

    The rule the rig showed (2026-12-15, 11:00-11:05 MSK): the complete units
    before the one holding the request's last prompt token become matchable
    (a prompt ending on a unit boundary leaves that unit out); a later request
    is served every leading unit the cache holds."""
    with LOCK:
        full = len(p) // UNIT
        last = full if len(p) % UNIT else full - 1
        leading = 0
        for k in range(full):
            if tuple(p[:UNIT * (k + 1)]) in FILLED:
                leading += 1
            else:
                break
        for k in range(max(0, last)):
            FILLED.add(tuple(p[:UNIT * (k + 1)]))
    return UNIT * leading


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/tokenize":
            if "messages" in body:
                n = 462 if body.get("tools") else 37
                ids = [100 + (i % 50) for i in range(n)]
            else:
                ids = [900 + int(hashlib.sha256(body.get("prompt", "").encode()).hexdigest(), 16) % 100000]
            out = {"tokens": ids, "count": len(ids), "max_model_len": 1000}
        elif self.path == "/v1/completions":
            p = body["prompt"]
            cached = cache(p)
            usage = {"prompt_tokens": len(p), "completion_tokens": 0, "total_tokens": len(p),
                     "prompt_tokens_details": {"cached_tokens": cached, "created_cache_tokens": None}}
            m = int(body.get("max_tokens", 0))
            if body.get("prompt_logprobs"):
                rows = [None]
                for pos in range(1, len(p)):
                    tok = p[pos]
                    d = {str(tok): {"logprob": g(pos, tok), "rank": 1, "decoded_token": "t"},
                         str(tok + 1): {"logprob": g(pos, tok) - 3.0, "rank": 2, "decoded_token": "u"}}
                    if pos % 50 == 20:
                        d["77"] = {"logprob": g(pos, tok) + 0.3, "rank": 1, "decoded_token": "w"}
                    rows.append(d)
                out = {"choices": [{"index": 0, "text": "", "finish_reason": "length", "logprobs": None,
                                    "prompt_logprobs": rows}], "usage": usage}
            elif m == 0:
                out = {"choices": [{"index": 0, "text": "", "finish_reason": "stop", "logprobs": None}], "usage": usage}
            else:
                as_ids = bool(body.get("return_tokens_as_token_ids"))
                name = (lambda t: f"token_id:{t}") if as_ids else (lambda t: f"tok{t}")
                toks, lps, tops = [], [], []
                for j in range(m):
                    pos = len(p) + j
                    if m == 1:
                        # a one-token read (the chunk table): the canonical next token is the
                        # model's choice, exactly the teacher-forced value plus what is planted
                        # for the chunk's size
                        chunk = len(p) - cached
                        e = (-1.0 if chunk % 16 == 5 else 0) + (-2.0 if (B and chunk % 16 == 9) else 0)
                        t, lp = nxt(p), g(len(p), nxt(p)) + e
                        top = {name(t): lp, name(7): lp - 2.0}
                        if pos % 50 == 20:
                            top = {name(77): lp + 0.3, name(t): lp}
                        toks.append(name(t)); lps.append(lp); tops.append(top)
                        continue
                    t = (2000 + j) if (B and j >= 5) else (1000 + j)
                    lp = g(pos, t) + (-0.5 if j == 2 else 0) + (-0.2 if B else 0)
                    top = {name(t): lp, name(7): lp - 2.0}
                    if j == 0:
                        top[name(nxt(p))] = lp - 0.05
                    if pos % 50 == 20:
                        top[name(77)] = lp - 0.3
                    toks.append(name(t)); lps.append(lp); tops.append(top)
                usage["completion_tokens"] = m
                out = {"choices": [{"index": 0, "text": "x" * m, "finish_reason": "length",
                                    "logprobs": {"tokens": toks, "token_logprobs": lps, "top_logprobs": tops}}],
                       "usage": usage}
        else:
            out = {"error": "no such path"}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
