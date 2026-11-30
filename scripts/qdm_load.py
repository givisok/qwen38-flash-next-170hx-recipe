#!/usr/bin/env python3
"""One long single request for the py-spy window (#58449 trial).

The same prompt, greedy, thinking off, 6000 tokens, as sd_bench sends its
tasks; prints one line with the wall time and the decode rate. The arm script
runs it in the background and samples the workers while it decodes.
"""
import json
import os
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]  # export QWEN38FN_API_KEY first
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}

PROMPT = (
    "Implement an in-memory relational table in Python: create, insert, select "
    "with filters and order by, update, delete, and a simple hash join between "
    "two tables. Output only Python source. No comments, no docstrings, no "
    "markdown fences. Then add tests and the helpers this needs. Keep writing code."
)


def main() -> None:
    body = {
        "model": "qwen3.8",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 6000,
        "temperature": 0,
        "top_p": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H
    )
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    dt = time.time() - t0
    u = d["usage"]
    print(
        f"wall={dt:.2f}s prompt={u['prompt_tokens']} completion={u['completion_tokens']} "
        f"{(u['completion_tokens'] - 1) / dt:.1f} tok/s (incl. prefill) "
        f"finish={d['choices'][0]['finish_reason']}"
    )


if __name__ == "__main__":
    main()
