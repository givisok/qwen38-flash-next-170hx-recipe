#!/usr/bin/env python3
# Repo copy of the rig's /root/qwen38fn/runs/nd/idle_check.py (paths inside are the rig's).
"""idle_check.py - is the engine idle? Prints "idle", or what is running and
waiting, from /metrics. The key, if the endpoint wants it, comes from the
environment and goes into a header only."""
import os
import re
import urllib.request

req = urllib.request.Request("http://127.0.0.1:8080/metrics")
key = os.environ.get("QWEN38FN_API_KEY")
if key:
    req.add_header("Authorization", "Bearer " + key)
try:
    text = urllib.request.urlopen(req, timeout=10).read().decode()
except Exception as e:  # noqa: BLE001
    print("metrics unavailable:", type(e).__name__)
    raise SystemExit(1)


def total(name):
    return sum(float(v) for v in re.findall(r"^vllm:%s\{[^}]*\} ([0-9.eE+-]+)" % name, text, re.M))


running, waiting = total("num_requests_running"), total("num_requests_waiting")
print("idle" if running == 0 and waiting == 0 else f"running {running:g} waiting {waiting:g}")
