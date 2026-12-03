#!/usr/bin/env python3
"""Breakdown of a worker's main thread from a py-spy raw capture (--format raw,
default 100 Hz), as used on the pure-decode windows of 2026-12-03.

usage: pyspy_decode_breakdown.py <raw file> <drafts in window> <decoders alive> <window s>
  drafts in window = delta of vllm:spec_decode_num_drafts_total over the window,
  decoders alive = requests decoding through it (the probe's summary.json `k`):
  steps = drafts / decoders, so every sample is worth 10 ms / steps per step.
A stack falls into the first category (list order) with a matching frame; the
leaf line of stage_host_rows that holds the stream sync is reported apart.
"""
import sys
from collections import Counter

# stage_host_rows lines holding the stream sync: upstream 789, the mmap reader
# v1 848, reader v2 924, reader v3 959 (the line moves with every edit)
SYNC_LEAVES = {"789", "848", "924", "959"}
CATEGORIES = [
    ("comms: wait last stage's tokens", ("PPHandler.receive",)),
    ("comms: wait prev stage", ("recv (", "wait (", "irecv (")),
    ("comms: send", ("isend", "send (", "broadcast (")),
    ("attn metadata", ("prepare_attn", "build_attn_metadata", "build_metadata")),
    ("PLE stage (ids, read, gather)", ("ngram_embedding.py", "host_staged_embedding.py")),
    ("model-state prepare", ("Qwen4ExpModelState.prepare_inputs",)),
    ("runner prepare_inputs", ("GPUModelRunner.prepare_inputs",)),
    ("postprocess / pp update", ("postprocess", "update_pp_decode_requests")),
    ("model forward (host)", ("model_executor", "/model.py", "forward (", "pp_hop", "sample")),
    ("scheduler rpc", ("_execute_worker_rpc", "MessageQueue", "worker_busy_loop")),
]
GROUPS = {
    "triton launch": ("triton/",),
    "torch op": ("torch/",),
    "numpy": ("numpy/",),
    "vllm code": ("vllm/",),
    "stdlib/other": (),
}


def leaf_group(leaf):
    for name, patterns in GROUPS.items():
        if any(p in leaf for p in patterns):
            return name
    return "stdlib/other"


def categorize(chain):
    leaf = chain[-1]
    if leaf.startswith("stage_host_rows (") and leaf.rsplit(":", 1)[1].rstrip(")") in SYNC_LEAVES:
        return "wait GPU-sampled tokens (PLE sync)"
    for name, patterns in CATEGORIES:
        if any(any(p in frame for p in patterns) for frame in chain):
            return name
    return "other"


def main():
    path, drafts, alive, seconds = (
        sys.argv[1],
        float(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
    )
    steps = drafts / alive
    totals, leaves = Counter(), {}
    samples = 0
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            _, _, rest = line.partition(": ")
            frames, _, count = rest.rpartition(" ")
            chain = frames.split(";")
            if chain[0] != "MainThread":
                continue
            count = int(count)
            samples += count
            name = categorize(chain)
            totals[name] += count
            leaves.setdefault(name, Counter())[leaf_group(chain[-1])] += count
    share = 10.0  # ms per sample at py-spy's default 100 Hz
    per = share * samples / steps
    print(f"  {samples} samples; {steps:.0f} steps in {seconds:.2f} s -> {per:.2f} ms/step")
    for name, count in totals.most_common():
        groups = ", ".join(
            f"{g} {100 * n / count:.0f}%"
            for g, n in leaves[name].most_common(3)
            if n * 5 >= count
        )
        print(f"    {count * share / steps:6.2f} ms/step {100 * count / samples:5.1f}%  "
              f"{name}  [{groups}]")


if __name__ == "__main__":
    main()
