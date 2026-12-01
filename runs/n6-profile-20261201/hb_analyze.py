#!/usr/bin/env python3
"""py-spy raw (collapsed) files from the three PP workers: per worker, the
MainThread sample total, the wait/active split by leaf, top leaves, and the
share of frames of interest anywhere on the stack (ms at 100 Hz)."""
import collections, re, sys

WAIT = re.compile(r"(wait|synchronize|Synchronize|poll|select|recv|sleep|acquire|lock|Lock|Event|get_result|result\b)", re.I)
SYNC = re.compile(r"(synchronize|item\b|tolist|cpu\b|numpy|to\(|nonzero|copy_|_synchronize|current_stream|record_stream|Event\.)", re.I)
WATCH = ["execute_model", "stage_host_rows", "propose", "num_draft_steps", "fused_marlin_moe", "canonical_token_order",
         "moe_align_block_size", "topk", "select_experts", "fused_experts", "forward", "sample", "sampler", "_prepare_inputs",
         "build_attn_metadata", "build", "gdn", "chunk_gated_delta", "fused_sigmoid_gating", "qsa", "indexer", "pp_hop",
         "send", "recv", "broadcast", "all_reduce", "dynamo", "compiled", "runnable", "cudagraph", "CUDAGraph", "replay",
         "prepare_inputs", "make_dummy", "scheduler", "get_forward_context", "_dummy_run", "execute", "_process_multimodal",
         "linear_attn", "self_attn", "mlp", "hc_", "hyper", "ple", "embedding", "ngram", "draft", "_run_fused", "_multi_step"]

def frames_of(stack):
    # "Class.frame (file:line)" parts separated by ';'
    out = []
    for part in stack.split(";"):
        part = part.strip()
        m = re.match(r"^(?:([\w.]+)\.)?(\w+) \(([^)]*)\)$", part)
        if m:
            out.append((m.group(2), m.group(3)))
        else:
            out.append((part, "?"))
    return out

def main():
    for path in sys.argv[1:]:
        worker = re.search(r"(Worker_PP\d)", path).group(1)
        per_thread = collections.Counter()
        leaf_cnt = collections.Counter()
        wait = active = sync = 0
        anywhere = collections.Counter()
        file_cnt = collections.Counter()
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
            # stage_host_rows:789 IS torch.accelerator.current_stream().synchronize()
            is_sync = bool(SYNC.search(leaf)) or (leaf == "stage_host_rows" and leaf_loc.endswith(":789"))
            if WAIT.search(leaf) or is_sync:
                wait += cnt
                if is_sync:
                    sync += cnt
            else:
                active += cnt
            seen = set()
            for name, loc in fr:
                for w in WATCH:
                    if w.lower() in name.lower() and w not in seen:
                        anywhere[w] += cnt; seen.add(w)
                b = loc.split("/")[-1]
                if b.endswith(".py") and "vllm/" in loc:
                    file_cnt[b] += 0  # placeholder for files (not counted to avoid multi-count)
        total = wait + active
        step_ms = 30.2
        print(f"\n######## {worker}: MainThread samples {total} = {total/100:.1f} s of 22 (py-spy saw the thread {100*total/2200:.0f}% of the window)")
        print(f"  blocked waiting {100*wait/max(total,1):.1f}% = {wait/100:.1f} s -> {step_ms*wait/max(total,1):.1f} ms per {step_ms:.1f} ms step (explicit GPU stream sync {100*sync/max(total,1):.1f}%, comms/other {100*(wait-sync)/max(total,1):.1f}%)")
        print(f"  host work      {100*active/max(total,1):.1f}% = {active/100:.1f} s -> {step_ms*active/max(total,1):.1f} ms per step")
        print("  threads:", dict(per_thread.most_common(6)))
        print("  top leaves (seconds of the 22 s window; ms per 30.2 ms step):")
        for k, v in leaf_cnt.most_common(22):
            print(f"    {v/100:6.2f} s {100*v/max(total,1):5.1f}% {step_ms*v/max(total,1):6.2f} ms/step  {k[:140]}")
        print("  anywhere on the stack (a sample counts once per keyword):")
        for k, v in anywhere.most_common(28):
            print(f"    {v/100:6.2f} s {100*v/max(total,1):5.1f}% {step_ms*v/max(total,1):6.2f} ms/step  {k}")

if __name__ == "__main__":
    main()
