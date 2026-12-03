#!/usr/bin/env python3
"""py-spy raw files of a SOLO cold-prefill window (no decoders): per PP worker, the
MainThread time per prefill step in six buckets (PLE row reads, the PLE stream sync,
attention metadata, input preparation, PP receive, the rest of the forward's launches).
Usage: mix_solo.py <draw_dir> <prompt_tokens> <tokens_per_step>"""
import collections, glob, re, sys

d, prompt_tokens, per_step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
steps = prompt_tokens / per_step


def frames(st):
    out = []
    for part in st.split(";"):
        part = part.strip()
        m = re.match(r"^(?:([\w.]+)\.)?(\w+) \(([^)]*)\)$", part)
        out.append((m.group(2), m.group(3)) if m else (part, "?"))
    return out


print(f"{prompt_tokens} prompt tokens in ~{steps:.1f} steps of {per_step} tokens")
for w in ("PP0", "PP1", "PP2"):
    paths = glob.glob(f"{d}/raw_storm_Worker_{w}_*.txt")
    if not paths:
        continue
    tot = 0
    buckets = collections.Counter()
    leaves = collections.Counter()
    for line in open(paths[0], errors="replace"):
        try:
            stack, cnt = line.rstrip("\n").rsplit(" ", 1)
            cnt = int(cnt)
        except ValueError:
            continue
        m = re.match(r"^thread \(?(\d+)\)?: (.*)$", stack)
        if not m:
            continue
        rest = m.group(2)
        if ";" not in rest:
            continue
        tname, st = rest.split(";", 1)
        if tname.strip() != "MainThread":
            continue
        fr = frames(st)
        tot += cnt
        names = [f"{n} ({l.split('/')[-1]})" for n, l in fr]
        leaves[names[-1]] += cnt

        def has(sub):
            return any(sub in x for x in names)

        if has("_read_rows"):
            b = "PLE row reads (_read_rows, host, GPU idle)"
        elif has("stage_host_rows"):
            b = "PLE stream sync (stage_host_rows:789, GPU busy)"
        elif has("build_attn_metadata"):
            b = "attention metadata"
        elif has("recv (distributed_c10d.py") or has("wait (parallel_state.py"):
            b = "PP receive (waiting for the previous stage)"
        elif has("prepare_inputs"):
            b = "input preparation (other)"
        else:
            b = "forward launches (eager, non-PLE)"
        buckets[b] += cnt
    ms = lambda c: c / 100 / steps * 1000
    print(f"\n{w}: {tot / 100:.2f} s of MainThread samples = {ms(tot):.0f} ms seen per step")
    for b, c in buckets.most_common():
        print(f"   {ms(c):7.1f} ms/step  {100 * c / tot:5.1f}%  {b}")
    print("   top leaves: " + " | ".join(f"{k.split(' (')[0]}@{k.split(':')[-1].rstrip(')')} {ms(v):.0f} ms" for k, v in leaves.most_common(6)))
