#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Construct the models of a serving config without weights - what a boot does
up to the point where the weights are read - on the vLLM of the tree this runs
from: every layer of the target model and of the draft model is built, on the
meta device, in one process. A refusal the config check cannot see shows up
here in a minute, beside a serving production (2026-12-10: "Invalid layer_type
qwen_sparse_attention" in the first decoder layer of every stage, after 18
minutes of GPU tests and with the server already down).

Not covered: the weights, the KV cache sizing, anything at run time (kernels
at the first forward), the pipeline split (one process builds every layer),
the sharing of the target's embed and head with the draft.

usage: python3 jump-modelcheck.py <config.yml>
Run it as the serving launcher mounts the tree - the image's package with the
tree's files over it, `PYTHONPATH` on it - with one CUDA device visible (some
config rules look at the platform).
Exit status 0 when the models are built, 1 otherwise (the error's traceback).
"""

import argparse
import collections
import sys
import time

WATCHED = ("Attention", "DeltaNet", "MoeBlock", "PLE", "DecoderLayer", "Indexer", "MTP", "Head")


def build(initialize_model, vllm_config, model_config, label):
    """One model on the meta device; prints what was built."""
    import torch

    t0 = time.time()
    with torch.device("meta"):
        model = initialize_model(vllm_config=vllm_config, model_config=model_config)
    report(model, label, time.time() - t0)
    return model


def report(model, label, built):
    # What the weights take as stored (packed or quantized): not a count of
    # parameters.
    stored = sum(p.numel() for p in model.parameters())
    device = next(model.parameters()).device
    print(f"{label.upper()} MODEL BUILT in {built:.0f} s: {type(model).__name__}, "
          f"{stored:,} stored weight elements on {device}")
    kinds = collections.Counter(type(m).__name__ for m in model.modules())
    for name, n in sorted(kinds.items()):
        if any(word in name for word in WATCHED):
            print(f"  {name:<44} {n}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ns = ap.parse_args()

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser("jump-modelcheck")
    parser = make_arg_parser(parser)
    engine_args = AsyncEngineArgs.from_cli_args(parser.parse_args(["--config", ns.config]))
    vllm_config = engine_args.create_engine_config()
    print(f"engine config built: model {vllm_config.model_config.model}")
    # One process builds every layer: no pipeline or tensor split (a layer's
    # construction does not depend on the stage that will own it).
    vllm_config.parallel_config.pipeline_parallel_size = 1
    vllm_config.parallel_config.tensor_parallel_size = 1

    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.model_loader.utils import initialize_model

    # The config is set for the whole build: the distributed setup reads it
    # too, not only the models' constructors. The meta device is only for the
    # models: the distributed setup moves real tensors between devices.
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method="tcp://127.0.0.1:29517", backend="nccl")
        ensure_model_parallel_initialized(1, 1)
        build(initialize_model, vllm_config, vllm_config.model_config, "target")

        spec = vllm_config.speculative_config
        draft_config = getattr(spec, "draft_model_config", None)
        if spec is None or draft_config is None:
            print("draft model: none in the config")
        elif not hasattr(spec, "apply_draft_overrides"):
            print(f"draft model: NOT BUILT - {type(spec).__name__} has no apply_draft_overrides")
        else:
            # As load_eagle_model does it: the draft's own overrides on the
            # engine's config, then the draft's architecture from them.
            draft = build(initialize_model, spec.apply_draft_overrides(vllm_config), draft_config, "draft")
            breakdown(draft)
    return 0


def breakdown(model, depth=3):
    """The stored weight elements by module path, to `depth` names: what
    differs between two bases is seen here, not in the total."""
    sums = collections.Counter()
    for name, p in model.named_parameters():
        sums[".".join(name.split(".")[:depth])] += p.numel()
    print("  by module (stored weight elements):")
    for path, n in sums.most_common(12):
        print(f"    {path:<44} {n:,}")


if __name__ == "__main__":
    sys.exit(main())
