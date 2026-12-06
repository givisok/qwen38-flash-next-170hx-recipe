#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/pub/long_resends.py (2026-12-06).
"""long_resends.py <n> - the long cached turn (ab_batt's ladder prefix + its
1,728-token tail, 76,817 tokens) resent n times; prints every ttft and hdr in
ms and the medians. The key stays in ab_batt's own helper."""
import statistics
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

n = int(sys.argv[1])
ru = open(ab_batt.RU_BLOCK_PATH, encoding="utf-8").read()
prefix = (ru + "\n\n") * 20 + "\n" + ab_batt.filler(36000, "PFX-0001")
text = prefix + "\n\n" + ab_batt.gen_text(1728, "ladder-1728-0") + ab_batt.OK_TAIL
ab_batt.chat_stream(text, max_tokens=2)
time.sleep(1)
rs = []
for _ in range(n):
    rs.append(ab_batt.chat_stream(text, max_tokens=2))
    time.sleep(0.25)
h = [r["t_hdr"] * 1000 for r in rs]
t = [r["ttft"] * 1000 for r in rs]
print("LR | hdr " + " ".join(f"{x:.0f}" for x in h))
print("LR | ttft " + " ".join(f"{x:.0f}" for x in t))
print(f"LR | medians hdr {statistics.median(h):.1f} ttft {statistics.median(t):.1f}; engine part {statistics.median(t) - statistics.median(h):.1f}")
