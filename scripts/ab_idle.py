#!/usr/bin/env python3
"""Is the server idle? Prints running/waiting request counts (never the key)."""
import json
import re
import sys
import urllib.error
import urllib.request

CFG = "/root/qwen38fn/configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml"
BASE = "http://127.0.0.1:8080"

key = re.search(r"^api-key:\s*(\S+)", open(CFG, encoding="utf-8").read(), re.M).group(1)
hdr = {"Authorization": "Bearer " + key}
try:
    with urllib.request.urlopen(urllib.request.Request(BASE + "/v1/models", headers=hdr), timeout=10) as r:
        code = r.status
except urllib.error.HTTPError as e:
    code = e.code
except Exception as e:  # connection refused while the server is down
    print(json.dumps({"http": None, "error": type(e).__name__}))
    sys.exit(2)
out = {"http": code}
if code == 200:
    txt = urllib.request.urlopen(urllib.request.Request(BASE + "/metrics", headers=hdr), timeout=30).read().decode()
    for n in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
        out[n.split(":")[1]] = sum(float(l.rsplit(" ", 1)[1]) for l in txt.splitlines() if l.startswith(n + "{"))
print(json.dumps(out))
