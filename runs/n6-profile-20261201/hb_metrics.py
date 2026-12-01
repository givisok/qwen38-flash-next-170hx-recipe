"""Three spec-decode counters + the running/waiting gauges, one JSON line (key from env, header only)."""
import json, os, urllib.request
req = urllib.request.Request("http://127.0.0.1:8080/metrics", headers={"Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]})
txt = urllib.request.urlopen(req, timeout=60).read().decode()
want = ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_drafts_total")
out = {"t": None}
import time; out["t"] = time.time()
for line in txt.splitlines():
    for k in want:
        if line.startswith(k + "{"):
            out[k.split(":")[1]] = float(line.rsplit(" ", 1)[1])
    if line.startswith("vllm:num_requests_running{"):
        out["running"] = float(line.rsplit(" ", 1)[1])
print(json.dumps(out))
