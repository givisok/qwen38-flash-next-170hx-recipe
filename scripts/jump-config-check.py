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
Exit status 0 when the engine config builds and the layer-type gate holds,
3 when the gate fails (the config builds, but the model's code of this tree
cannot take one of the layer types the config ends with).
"""

import argparse
import glob
import os
import re
import sys

import yaml

PLATFORM = "nvidia"


def registry_module(registry_text: str, architecture: str):
    """The module the registry maps the architecture to, read from the
    registry's source without importing it:
    '"Qwen4ExpForConditionalGeneration": ("vllm.models.qwen4_exp", "...")'."""
    m = re.search(r'"' + re.escape(architecture) + r'"\s*:\s*\(\s*"([^"]+)"', registry_text)
    return m.group(1) if m else None


def gate_files(vllm_dir: str, module: str, platform: str = PLATFORM):
    """The Python files of the model's implementation for one platform: a
    package's own files plus its platform subpackage, recursively (the other
    platforms are not the code that will run); or the single module file."""
    rel = module.split(".", 1)[1].replace(".", "/") if "." in module else module
    pkg = os.path.join(vllm_dir, rel)
    if not os.path.isdir(pkg):
        return [pkg + ".py"] if os.path.exists(pkg + ".py") else []
    files = sorted(f for f in glob.glob(os.path.join(pkg, "*.py")) if os.path.isfile(f))
    sub = os.path.join(pkg, platform)
    if os.path.isdir(sub):
        files += sorted(glob.glob(os.path.join(sub, "**", "*.py"), recursive=True))
    return files


def layer_type_verdict(layer_types, texts):
    """(status, message) for the layer types the text config ends with, after
    the yml's hf-overrides, against the model's code. "pass": every name is
    one the code writes as a string; "fail": the code writes some of the
    names and not another - that one is a spelling of another time (a bridge
    left in a serving yml: 2026-12-10, a candidate that could not boot and 36
    minutes of downtime); "undecided" when the code writes none, or the model
    has a single kind of layer - nothing to compare."""
    names = list(dict.fromkeys(layer_types))
    if len(names) < 2:
        return "undecided", f"one kind of layer ({names[0] if names else 'none'}): nothing to compare"
    whole = "\n".join(texts)
    found = [n for n in names if f'"{n}"' in whole or f"'{n}'" in whole]
    missing = [n for n in names if n not in found]
    counts = ", ".join(f"{n} x{list(layer_types).count(n)}" for n in names)
    if not missing:
        return "pass", f"{counts}: every name is one the model's code writes"
    if not found:
        return "undecided", f"{counts}: the model's code writes none of the names as strings"
    return "fail", (f"{counts}: the model's code writes {found} but never {missing} - "
                    "a layer-type spelling of another base (the yml's hf-overrides bridge?)")


def _layer_type_gate(vllm_config) -> int:
    """The gate on a built engine config. Prints what it read; returns the
    exit status (0, or 3 when it fails)."""
    model_config = vllm_config.model_config
    text_config = getattr(model_config, "hf_text_config", None)
    layer_types = list(getattr(text_config, "layer_types", None) or [])
    if not layer_types:
        print("layer types      none in the text config: the gate does not apply")
        return 0
    import vllm

    vllm_dir = os.path.dirname(os.path.abspath(vllm.__file__))
    registry = os.path.join(vllm_dir, "model_executor", "models", "registry.py")
    architecture = (getattr(model_config, "architecture", None)
                    or (getattr(text_config, "architectures", None) or ["?"])[0])
    module = None
    if os.path.exists(registry):
        with open(registry, encoding="utf-8") as f:
            module = registry_module(f.read(), architecture)
    if module is None:
        print(f"layer types      {sorted(set(layer_types))}: UNDECIDED, no registry entry for {architecture}")
        return 0
    files = gate_files(vllm_dir, module)
    texts = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            texts.append(f.read())
    status, message = layer_type_verdict(layer_types, texts)
    where = os.path.relpath(os.path.dirname(files[0]), vllm_dir) if files else module
    print(f"layer types      {status}: {message} ({len(files)} files of {where}/ and {PLATFORM}/)")
    if status == "fail":
        print("LAYER-TYPE GATE FAILED: this config builds, but the model of this tree "
              "refuses a layer type at load - fix the config (or the bridge in the yml), "
              "do not boot it")
        return 3
    return 0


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
    return _layer_type_gate(vllm_config)


if __name__ == "__main__":
    sys.exit(main())
