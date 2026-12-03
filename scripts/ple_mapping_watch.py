#!/usr/bin/env python3
"""CT101, read-only: sample the vLLM processes' page tables (VmPTE) and the resident
size of their PLE shard mappings from /proc every 5 s - how much of the table the
worker has mapped (2026-12-03, reader v3's background walk and v2's first touches).
SAMPLE_SECONDS (default 600) bounds the run; the CT sees the model at /home/models."""
import glob
import json
import os
import time

END = time.time() + float(os.environ.get("SAMPLE_SECONDS", "600"))
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
HEX = set("0123456789abcdef-")

index = json.load(open(glob.glob("/home/models/qwen38fn-awq-g32/*.index.json")[0]))
SHARDS = {os.path.basename(v) for k, v in index["weight_map"].items() if k.startswith(PREFIX)}


def vllm_procs():
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as handle:
                cmd = handle.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        mine = ("sd_bench", "l1-v3", "v3-pte", "solo_ttft", "ple-autowarm", "ple_resident", "nd_probe")
        if ("VLLM::" in cmd or "vllm" in cmd or "multiprocessing" in cmd) and not any(m in cmd for m in mine):
            found.append((int(entry), cmd[:14]))
    return sorted(found)


def stats(pid):
    """(VmPTE MB, Rss MB of the PLE shard mappings) or None when it is gone."""
    try:
        pte = 0
        with open(f"/proc/{pid}/status") as handle:
            for line in handle:
                if line.startswith("VmPTE:"):
                    pte = int(line.split()[1])
        shard = mapped = 0
        on_shard = False
        with open(f"/proc/{pid}/smaps") as handle:
            for line in handle:
                head = line.split()[0] if line.strip() else ""
                if head and set(head) <= HEX and "-" in head:
                    name = line.rstrip("\n").rpartition("/")[2]
                    on_shard = name in SHARDS
                    mapped += on_shard
                elif on_shard and line.startswith("Rss:"):
                    shard += int(line.split()[1])
    except (OSError, IndexError, ValueError):
        return None
    return pte // 1024, shard // 1024, mapped


while time.time() < END:
    parts = []
    for pid, name in vllm_procs():
        s = stats(pid)
        if s:
            parts.append(f"{name} pte {s[0]} MB / PLE maps {s[2]}, rss {s[1]} MB")
    print(time.strftime("%H:%M:%S"), "UTC", " | ".join(parts[1:]), flush=True)
    time.sleep(5)
