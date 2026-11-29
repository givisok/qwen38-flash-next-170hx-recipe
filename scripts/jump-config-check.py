# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check a serving config (a `vllm serve --config` YAML) against the vLLM of
the tree this runs from, as far as one can without a GPU: the argument parser
accepts every key, and the engine config builds from it (model config,
tokenizer, cache and scheduler config, speculative config). No weights are
read. Meant for the base-jump prep: the rig's production config on the new
base. Run it inside the test image with the model directory mounted.

usage: python3 jump-config-check.py <config.yml> [--drop KEY ...]
  --drop: keys to remove first (top level, or dotted), e.g. ones the new
          base removed. Prints what was dropped.
Exit status 0 when the engine config builds.
"""

import argparse
import sys

import yaml


def _drop(config: dict, key: str):
    parts = key.split(".")
    node = config
    for part in parts[:-1]:
        node = node.get(part, {})
    if isinstance(node, dict) and parts[-1] in node:
        value = node.pop(parts[-1])
        print(f"dropped {key} = {value!r}")
    else:
        print(f"(drop: {key} is not in the config)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--drop", action="append", default=[])
    ns = ap.parse_args()
    with open(ns.config) as f:
        config = yaml.safe_load(f)
    for key in ns.drop:
        _drop(config, key)

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser("jump-config-check")
    parser = make_arg_parser(parser)
    # The parser reports every key it does not know and exits.
    path = ns.config
    if ns.drop:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
            yaml.safe_dump(config, f)
            path = f.name
    args = parser.parse_args(["--config", path])
    engine_args = AsyncEngineArgs.from_cli_args(args)
    print(f"parser: every key accepted; engine args of type {type(engine_args).__name__}")

    # Build the configs. This reads the model's config and tokenizer, not its
    # weights, and never touches a GPU.
    vllm_config = engine_args.create_engine_config()
    spec = vllm_config.speculative_config
    print("engine config built:")
    print(f"  model            {vllm_config.model_config.model}")
    print(f"  dtype            {vllm_config.model_config.dtype}")
    print(f"  max_model_len    {vllm_config.model_config.max_model_len}")
    print(f"  parallel         tp={vllm_config.parallel_config.tensor_parallel_size} "
          f"pp={vllm_config.parallel_config.pipeline_parallel_size}")
    cache = vllm_config.cache_config
    print(f"  cache            block_size={cache.block_size} kv_dtype={cache.cache_dtype} "
          f"prefix_caching={cache.enable_prefix_caching}")
    for name in ("prefix_cache_retention_interval", "prefix_match_unit", "mamba_cache_mode",
                 "mamba_ssm_cache_dtype"):
        print(f"                   {name}={getattr(cache, name, '<no such field>')}")
    sched = vllm_config.scheduler_config
    print(f"  scheduler        max_num_seqs={sched.max_num_seqs} "
          f"max_num_batched_tokens={sched.max_num_batched_tokens} "
          f"async_scheduling={getattr(vllm_config, 'async_scheduling', '?')}")
    if spec is None:
        print("  speculative      none")
    else:
        print(f"  speculative      method={spec.method} model={spec.model} "
              f"num_speculative_tokens={spec.num_speculative_tokens}")
        print(f"                   lookup window={spec.prompt_lookup_min}..{spec.prompt_lookup_max} "
              f"speculator={type(spec.speculator_config).__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
