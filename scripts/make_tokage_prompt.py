#!/usr/bin/env python3
"""make_tokage_prompt.py <out> - writes tokage.py's prompt (the 77k-token text
it sends to /tokenize) to a file, for the side-container probes that must work
on the same text (tokprobe_side.py, tokage_side.py). On CT 101, where ab_batt
is: python3 runs/nd/pub/make_tokage_prompt.py runs/nd/ptc-gate/tokage-prompt.txt
"""
import sys

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

ru = open(ab_batt.RU_BLOCK_PATH, encoding="utf-8").read()
prefix = (ru + "\n\n") * 20 + "\n" + ab_batt.filler(36000, "PFX-0001")
text = prefix + "\n\n" + ab_batt.gen_text(1728, "ladder-1728-0") + ab_batt.OK_TAIL
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write(text)
print(f"wrote {sys.argv[1]}: {len(text)} chars")
