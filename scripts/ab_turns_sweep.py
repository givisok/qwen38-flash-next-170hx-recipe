#!/usr/bin/env python3
"""Where does turn 2 resume, as a function of turn 1's REPLY length? (live)

For each reply length L: a fresh conversation (24k-token first message, so the
prompt ends off any block boundary), turn 1 answers with ~L tokens, turn 2 adds
a short user message. Prints, for turn 2, where the cache hit ended relative to
turn 1's sequence end (prompt + reply).

usage: python3 ab_turns_sweep.py <tag>
"""
import json
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402
_argv = sys.argv[1:]
sys.argv = [sys.argv[0]]  # ab_turns parses argv at import; do not feed it ours
from ab_turns import chat, user_tokens  # noqa: E402

sys.argv = [sys.argv[0]] + _argv

tag = sys.argv[1] if len(sys.argv) > 1 else "sweep"
m.wait_quiet()
print(f"== {tag}: block={1728}; resume = prompt_end + reply - (hit end)", flush=True)
print("  L~ | prompt1 | reply | seq_end | hit(turn2) | tokens NOT reused | of which past prompt end", flush=True)
rows = []
LENGTHS = (
    [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2
    else (2, 40, 120, 300, 700, 1500, 2500, 3600, 5200)
)
for i, L in enumerate(LENGTHS):
    doc = m.filler(24000, f"sweep-{tag}-{i}")
    msgs = [{"role": "user", "content": doc}]
    if L > 2:
        msgs[0]["content"] += (
            f"\n\nWrite a plain-text description of the records above in about {int(L * 0.72)} words. "
            "No lists, no headings, no markdown."
        )
    else:
        msgs[0]["content"] += "\n\nReply with the single word OK."
    r1 = chat(msgs, max(2, L + 60))
    seq_end = r1["prompt_tokens"] + (r1["completion_tokens"] or 0)
    msgs.append({"role": "assistant", "content": r1["text"]})
    msgs.append({"role": "user", "content": m.gen_text(600, f"sweep2-{tag}-{i}") + "\n\nReply with the single word OK."})
    t0 = time.time()
    r2 = chat(msgs, 2)
    not_reused = seq_end - r2["cached_tokens"]
    row = {
        "L": L,
        "prompt1": r1["prompt_tokens"],
        "reply": r1["completion_tokens"],
        "finish1": r1["finish"],
        "seq_end": seq_end,
        "hit2": r2["cached_tokens"],
        "new2": r2["prompt_tokens"] - r2["cached_tokens"],
        "ttft2": r2["ttft"],
        "not_reused": not_reused,
        "prompt_end_minus_hit": r1["prompt_tokens"] - r2["cached_tokens"],
    }
    rows.append(row)
    print(
        f"  {L:4d} | {row['prompt1']:7d} | {row['reply']:5d} | {seq_end:7d} | {row['hit2']:10d} | {not_reused:16d} "
        f"| {row['prompt_end_minus_hit']:8d}  (turn2 ttft {r2['ttft']:.2f}s, new {row['new2']})",
        flush=True,
    )
    time.sleep(2)
with open(f"/root/qwen38fn/runs/mnbt-ab/{tag}-turns-sweep.json", "w", encoding="utf-8") as f:
    json.dump(rows, f)
