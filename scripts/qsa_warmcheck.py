"""Warm the QSA split-K kernel the way the boot does, for each Q dtype the
layer can have (VLLM_QWEN4_QSA_FP8_Q: FP8-e4m3, BF16, None = the cache's own
dtype). qsa_warmcheck.sh runs it inside the test image beside the serving
container with a fork tree as the imported package. Exit 1 when one of them
does not compile: such a tree cannot boot with that value of the knob. A tree
without the switch (no q_dtype in the warmup) is warmed once, as its boot
does. --cache bf16 warms a BF16 cache instead of the FP8 one."""
import argparse
import inspect
import json
import sys
import time

import torch

# the boot's import: the module that owns the warmup call
from vllm.model_executor.warmup.qwen4_exp_qsa_warmup import (  # noqa: E402
    qwen4_exp_qsa_triton_warmup,  # noqa: F401
)
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument(
    "--config", default="/extra/config.json", help="the model's config.json"
)
ap.add_argument(
    "--cache",
    choices=("fp8", "bf16"),
    default="fp8",
    help="the KV cache's form: fp8 = raw e4m3 bytes (kv-cache-dtype fp8_e4m3 "
    "below sm_89), bf16 = a BF16 cache (kv-cache-dtype auto)",
)
args = ap.parse_args()

print("qsa module:", qsa_ops.__file__)
cfg = json.load(open(args.config))
cfg = cfg.get("text_config", cfg)
head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
compress_ratio = cfg["indexer_compress_ratio"]
block_topk = cfg.get("indexer_token_topk", cfg["indexer_budget"]) // compress_ratio
num_heads = cfg["num_attention_heads"]
num_kv_heads = cfg.get("num_key_value_heads") or num_heads
print(
    f"capability {torch.cuda.get_device_capability()} head_dim {head_dim} "
    f"heads {num_heads}/{num_kv_heads} block_topk {block_topk} cr {compress_ratio} "
    f"cache {args.cache}"
)

# the cache as the engine hands it over: raw e4m3 bytes below sm_89 for an FP8
# cache, bfloat16 for a BF16 one
kv = torch.zeros(
    64,
    num_kv_heads,
    1728,
    2 * head_dim,
    dtype=torch.uint8 if args.cache == "fp8" else torch.bfloat16,
    device="cuda",
)
block_table = torch.zeros(4, 16, dtype=torch.int32, device="cuda")
warm = qsa_ops.warmup_qsa_sparse_paged_attention
if "q_dtype" not in inspect.signature(warm).parameters:
    print(
        "knob: none in this tree (VLLM_QWEN4_QSA_FP8_Q is not read); "
        "the boot's own choice only"
    )
    cases = [("the boot's own choice", {})]
elif args.cache == "bf16":
    # a BF16 cache takes BF16 Q only
    cases = [
        ("BF16 (a BF16 cache takes BF16 Q)", {"q_dtype": torch.bfloat16}),
        ("None (the cache's own dtype)", {"q_dtype": None}),
    ]
else:
    cases = [
        (
            "FP8-e4m3 (FP8_Q=1; upstream's default on an FP8 cache)",
            {"q_dtype": torch.float8_e4m3fn},
        ),
        ("BF16 (FP8_Q=0)", {"q_dtype": torch.bfloat16}),
        ("None (the cache's own dtype)", {"q_dtype": None}),
    ]
rc = 0
for name, extra in cases:
    t0 = time.time()
    try:
        warm(
            kv,
            block_table,
            num_query_heads=num_heads,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
            **extra,
        )
        print(f"q_dtype {name}: OK in {time.time() - t0:.1f}s")
    except Exception as e:  # noqa: BLE001 - the boot's failure is the answer
        rc = 1
        # one line: a Triton CompilationError carries its reason on the 2nd
        reason = " | ".join(
            part.strip() for part in str(e).splitlines() if part.strip()
        )
        print(
            f"q_dtype {name}: FAILED after {time.time() - t0:.1f}s: "
            f"{type(e).__name__}: {reason[:300]}"
        )
print("WARMCHECK", "FAIL" if rc else "OK")
sys.exit(rc)
