#!/usr/bin/env python3
"""py-spy raw (collapsed) files of the #71495 mixed-step probe: per worker and window,
MainThread time by leaf frame, the GDN builder's lines (the host-mask index lines of
the mixed branch in particular), the wait / host-work split, all per engine step.

Usage: mix_analyze.py <draw_dir>   (raw_ctl_*.txt, raw_storm_*.txt, summary.json)"""
import collections
import glob
import json
import os
import re
import sys

WAIT = re.compile(r"(wait|synchronize|Synchronize|poll|select|recv|sleep|acquire|lock|Lock|Event|get_result|result\b)", re.I)
SYNC = re.compile(r"(synchronize|item\b|tolist|cpu\b|numpy|to\(|nonzero|copy_|_synchronize|current_stream|record_stream|Event\.)", re.I)
# gdn_attn.py at the prod base: the lines that index a DEVICE tensor with a HOST bool mask
MASK_LINES = {537, 538, 539, 540, 541, 542, 550, 560, 578, 632}
ANYWHERE = ["execute_model", "_prepare_inputs", "build_attn_metadata", "build (vllm/v1/attention/backends/gdn_attn.py",
            "build (vllm/v1/attention/backends/short_conv_attn.py", "build (vllm/models/qwen4_exp/common/qsa_indexer.py",
            "stage_host_rows", "_read_rows", "propose", "sample", "fused_marlin_moe", "pp_hop", "update_block_table",
            "_build_chunk_metadata", "compute_causal_conv1d_metadata", "update_block_table_slot_mapping", "_update_states",
            "execute", "_sample", "compute_logits", "forward", "_dummy_run", "prepare_inputs"]


def frames_of(stack):
    out = []
    for part in stack.split(";"):
        part = part.strip()
        m = re.match(r"^(?:([\w.]+)\.)?(\w+) \(([^)]*)\)$", part)
        out.append((m.group(2), m.group(3)) if m else (part, "?"))
    return out


def analyze(path, window_s, steps):
    worker = re.search(r"(Worker_PP\d)", path).group(1)
    tag = "storm" if "raw_storm" in path else "control"
    per_thread = collections.Counter()
    leaf_cnt = collections.Counter()
    gdn = collections.Counter()
    anywhere = collections.Counter()
    wait = active = 0
    sync_leaf = 0
    n_lines = 0
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if not line:
            continue
        try:
            stack, cnt = line.rsplit(" ", 1)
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
        tname = tname.strip()
        per_thread[tname] += cnt
        if tname != "MainThread":
            continue
        n_lines += 1
        fr = frames_of(st)
        leaf, leaf_loc = fr[-1] if fr else ("?", "?")
        leaf_cnt[f"{leaf} ({leaf_loc})"] += cnt
        for name, loc in fr:
            if name == "build" and "gdn_attn.py" in loc:
                mm = re.search(r":(\d+)$", loc)
                if mm:
                    gdn[int(mm.group(1))] += cnt
        for w in ANYWHERE:
            if any(w in f"{n} ({l})" for n, l in fr):
                anywhere[w] += cnt
        is_sync = bool(SYNC.search(leaf)) or (leaf == "stage_host_rows" and leaf_loc.endswith(":789")) or \
            (leaf == "build" and "gdn_attn.py" in leaf_loc and leaf_loc.rsplit(":", 1)[-1].isdigit()
             and int(leaf_loc.rsplit(":", 1)[-1]) in MASK_LINES)
        if WAIT.search(leaf) or is_sync:
            wait += cnt
            if is_sync:
                sync_leaf += cnt
        else:
            active += cnt
    total = wait + active
    per_step = (lambda c: c / 100.0 / steps * 1000) if steps else (lambda c: float("nan"))
    print(f"\n######## {worker} [{tag}] MainThread {total/100:.2f} s seen in a {window_s:.2f} s window "
          f"({100*total/100/max(window_s,1e-9):.0f}%); steps in window {steps:.0f} -> {1000*window_s/max(steps,1e-9):.1f} ms per step")
    print(f"  blocked {100*wait/max(total,1):5.1f}% = {per_step(wait):6.2f} ms/step (explicit sync {100*sync_leaf/max(total,1):5.1f}% = {per_step(sync_leaf):6.2f} ms/step; "
          f"comms/other {100*(wait-sync_leaf)/max(total,1):5.1f}%)")
    print(f"  host work {100*active/max(total,1):5.1f}% = {per_step(active):6.2f} ms/step")
    print("  threads:", dict(per_thread.most_common(6)))
    print("  GDN builder lines with samples (line: ms per step; * = host-mask index of a device tensor):")
    for ln in sorted(gdn):
        if gdn[ln] < 3 and ln not in MASK_LINES:
            continue
        star = "*" if ln in MASK_LINES else " "
        print(f"    {star}{ln}: {gdn[ln]} samples = {per_step(gdn[ln]):6.3f} ms/step")
    print(f"    all host-mask index lines together: {sum(gdn[l] for l in MASK_LINES if l in gdn)} samples = "
          f"{per_step(sum(gdn[l] for l in MASK_LINES if l in gdn)):6.3f} ms/step")
    print("  top leaves (ms per step):")
    for k, v in leaf_cnt.most_common(24):
        print(f"    {per_step(v):7.3f} ms/step {100*v/max(total,1):5.1f}%  {k[:150]}")
    print("  anywhere on the stack (ms per step):")
    for k in ANYWHERE:
        if anywhere[k] and (tag == "storm" or anywhere[k] >= 0.01 * total):
            print(f"    {per_step(anywhere[k]):7.3f} ms/step  {k}")
    return {"worker": worker, "tag": tag, "total_ms_per_step": per_step(total), "wait_ms_per_step": per_step(wait),
            "active_ms_per_step": per_step(active), "mask_ms_per_step": per_step(sum(gdn[l] for l in MASK_LINES if l in gdn))}


def main():
    d = sys.argv[1]
    s = json.load(open(os.path.join(d, "summary.json")))
    m = s["metrics"]
    k = s["k"]
    rows = []

    def steps(a, b):
        # the iteration histogram is flushed with the stats every 10 s, so it cannot
        # bound a window; every decoding request drafts once per step it is in, and
        # the K decoders are in every step
        return (b["spec_decode_num_drafts_total"] - a["spec_decode_num_drafts_total"]) / k, "drafts/K"

    n_ctl, src_ctl = steps(m["c0"], m["c1"])
    n_st, src_st = steps(m["s0"], m["s1"])
    print(f"draw {s['draw']}: storm prompt_tokens={s['storm_prompt_tokens']} ttft={s['storm_ttft_s'] and round(s['storm_ttft_s'], 3)} s "
          f"prefill={s['storm_prefill_tok_s'] and round(s['storm_prefill_tok_s'])} tok/s; errors storm={s['storm_error']} decoders={s['decoder_errors']}")
    print(f"decoder completion tokens {s['decoder_completion_tokens']}")
    for n, v in s["decoder_rates_tok_s"].items():
        mean = s["decoder_rate_mean"][n]
        print(f"  decoders {n}: " + " ".join(f"{x:.1f}" for x in v) + (f"  mean {mean:.1f} tok/s" if mean else ""))
    for w in ("c0", "c1", "s0", "s1"):
        mm = m[w]
        print(f"  metrics[{w}]: " + ", ".join(f"{kk}={vv:.0f}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in sorted(mm.items())))
    print(f"steps: control {n_ctl:.0f} ({src_ctl}) in {s['window_ctl_s']:.2f} s = {1000*s['window_ctl_s']/max(n_ctl,1e-9):.1f} ms/step; "
          f"storm {n_st:.0f} ({src_st}) in {s['window_storm_s']:.2f} s = {1000*s['window_storm_s']/max(n_st,1e-9):.1f} ms/step")
    it0 = m["s1"].get("iteration_sum", 0) - m["s0"].get("iteration_sum", 0)
    print(f"storm window iteration tokens +{it0:.0f} -> {it0/max(n_st,1e-9):.0f} tokens per step; "
          f"decoders' drafts +{m['s1']['spec_decode_num_drafts_total'] - m['s0']['spec_decode_num_drafts_total']:.0f} "
          f"accepted +{m['s1']['spec_decode_num_accepted_tokens_total'] - m['s0']['spec_decode_num_accepted_tokens_total']:.0f}")
    for tag in ("ctl", "storm"):
        n = n_ctl if tag == "ctl" else n_st
        w = s["window_ctl_s"] if tag == "ctl" else s["window_storm_s"]
        for path in sorted(glob.glob(os.path.join(d, f"raw_{tag}_*.txt"))):
            rows.append(analyze(path, w, n))
    print("\n==== summary (ms per engine step)")
    print(f"{'worker':10s} {'window':8s} {'seen':>7s} {'blocked':>8s} {'hostwork':>8s} {'masklines':>9s}")
    for r in rows:
        print(f"{r['worker']:10s} {r['tag']:8s} {r['total_ms_per_step']:7.2f} {r['wait_ms_per_step']:8.2f} {r['active_ms_per_step']:8.2f} {r['mask_ms_per_step']:9.3f}")


if __name__ == "__main__":
    main()
