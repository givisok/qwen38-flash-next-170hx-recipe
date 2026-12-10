"""jump-config-check.py's layer-type gate on the workstation (stdlib only):
  python3 -m unittest tests/test_jump_config_check.py

The gate exists since 2026-12-10 (runs/base-jump-trial-20261210.txt): the
serving yml carries a layer_types bridge in hf-overrides, written with the
spelling of an older base; the engine config built on the new base, the
candidate could not boot ("Invalid layer_type qwen_sparse_attention"), and
the trial cost 36 minutes of downtime. The check builds the config from the
vLLM of the tree it runs in (tested on the rig, not here); these tests cover
the three pure parts: the registry read, the choice of files, the verdict.
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "jump_config_check", HERE.parent / "scripts" / "jump-config-check.py")
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

# vllm/model_executor/models/registry.py, as both bases write the entry.
REGISTRY = '''
    "Qwen3_5MoeForConditionalGeneration": (
        "vllm.models.qwen3_5",
        "Qwen3_5MoeForConditionalGeneration",
    ),
    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
    "Qwen4MoeForCausalLM": (
        "vllm.models.qwen4_moe",
        "Qwen4MoeForCausalLM",
    ),
'''

# vllm/models/qwen4_exp/nvidia/model.py: the dispatch of each base.
NEW_BASE = '''
        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(config, prefix=f"{prefix}.linear_attn")
        elif layer_type == "indexed_attention":
            self.self_attn = Qwen4ExpQSAAttention(config)
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")
'''
OLD_BASE = '''
# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")
        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(config)
        elif layer_type in _QSA_LAYER_TYPES:
            self.self_attn = Qwen4ExpQSAAttention(config)
'''
XPU_OF_THE_NEW_BASE = '''
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")
        elif layer_type in _QSA_LAYER_TYPES:
'''
BRIDGE_OF_THE_YML = ["linear_attention"] * 3 + ["qwen_sparse_attention"]
BRIDGE_RENAMED = ["linear_attention"] * 3 + ["indexed_attention"]


class Registry(unittest.TestCase):
    def test_entry_across_lines(self):
        self.assertEqual(cc.registry_module(REGISTRY, "Qwen4ExpForConditionalGeneration"),
                         "vllm.models.qwen4_exp")

    def test_the_neighbours_are_not_mistaken_for_it(self):
        # a prefix of the name is another architecture
        self.assertEqual(cc.registry_module(REGISTRY, "Qwen3_5MoeForConditionalGeneration"),
                         "vllm.models.qwen3_5")
        self.assertEqual(cc.registry_module(REGISTRY, "Qwen4Exp"), None)
        self.assertEqual(cc.registry_module("", "Qwen4ExpForConditionalGeneration"), None)


def make_tree(tmp):
    """vllm/models/qwen4_exp as the new base lays it out; the nvidia variant
    holds NEW_BASE."""
    pkg = tmp / "vllm" / "models" / "qwen4_exp"
    (pkg / "nvidia" / "ops").mkdir(parents=True)
    (pkg / "xpu").mkdir()
    (pkg / "amd").mkdir()
    (pkg / "__init__.py").write_text("x\n")
    (pkg / "common.py").write_text("x\n")
    (pkg / "notes.md").write_text("not python\n")
    (pkg / "nvidia" / "model.py").write_text(NEW_BASE)
    (pkg / "nvidia" / "mtp.py").write_text('layer_type="indexed_attention"\n')
    (pkg / "nvidia" / "ops" / "qsa.py").write_text("x\n")
    (pkg / "xpu" / "model.py").write_text(XPU_OF_THE_NEW_BASE)
    (pkg / "amd" / "model.py").write_text("x\n")
    return pkg


class Files(unittest.TestCase):
    def test_the_platform_s_files_and_the_package_s_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = make_tree(Path(tmp))
            files = [Path(f).relative_to(pkg).as_posix() for f in
                     cc.gate_files(str(Path(tmp) / "vllm"), "vllm.models.qwen4_exp")]
        self.assertEqual(files, ["__init__.py", "common.py", "nvidia/model.py", "nvidia/mtp.py",
                                 "nvidia/ops/qsa.py"])

    def test_another_platform_on_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = make_tree(Path(tmp))
            files = [Path(f).relative_to(pkg).as_posix() for f in
                     cc.gate_files(str(Path(tmp) / "vllm"), "vllm.models.qwen4_exp", "xpu")]
        self.assertEqual(files, ["__init__.py", "common.py", "xpu/model.py"])

    def test_a_package_without_platform_subpackages(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "vllm" / "models" / "plain").mkdir(parents=True)
            (Path(tmp) / "vllm" / "models" / "plain" / "__init__.py").write_text("x\n")
            files = cc.gate_files(str(Path(tmp) / "vllm"), "vllm.models.plain")
        self.assertEqual([Path(f).name for f in files], ["__init__.py"])

    def test_a_single_module_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "vllm" / "model_executor" / "models"
            d.mkdir(parents=True)
            (d / "qwen_old.py").write_text("x\n")
            files = cc.gate_files(str(Path(tmp) / "vllm"), "vllm.model_executor.models.qwen_old")
            self.assertEqual([Path(f).name for f in files], ["qwen_old.py"])
            self.assertEqual(cc.gate_files(str(Path(tmp) / "vllm"), "vllm.model_executor.models.none"), [])

    def test_read_as_the_gate_reads_it(self):
        # the whole chain on a tree: the yml's bridge against each base's code
        for code, bridge, status in ((NEW_BASE, BRIDGE_OF_THE_YML, "fail"),
                                     (NEW_BASE, BRIDGE_RENAMED, "pass"),
                                     (OLD_BASE, BRIDGE_OF_THE_YML, "pass")):
            with self.subTest(code=code.splitlines()[0][:40], bridge=bridge[-1]), \
                    tempfile.TemporaryDirectory() as tmp:
                make_tree(Path(tmp))
                pkg = Path(tmp) / "vllm" / "models" / "qwen4_exp" / "nvidia" / "model.py"
                pkg.write_text(code)
                files = cc.gate_files(str(Path(tmp) / "vllm"),
                                      cc.registry_module(REGISTRY, "Qwen4ExpForConditionalGeneration"))
                self.assertEqual(cc.layer_type_verdict(bridge, [Path(f).read_text() for f in files])[0],
                                 status)


class Verdict(unittest.TestCase):
    def test_the_trial_of_2026_12_10(self):
        status, message = cc.layer_type_verdict(BRIDGE_OF_THE_YML, [NEW_BASE])
        self.assertEqual(status, "fail")
        self.assertIn("linear_attention x3, qwen_sparse_attention x1", message)
        self.assertIn("['linear_attention'] but never ['qwen_sparse_attention']", message)

    def test_the_bridge_renamed(self):
        status, message = cc.layer_type_verdict(BRIDGE_RENAMED, [NEW_BASE])
        self.assertEqual(status, "pass")
        self.assertIn("every name is one the model's code writes", message)

    def test_the_old_base_takes_the_old_spelling(self):
        # why production boots with the same yml
        self.assertEqual(cc.layer_type_verdict(BRIDGE_OF_THE_YML, [OLD_BASE])[0], "pass")

    def test_another_platform_s_code_does_not_count(self):
        # The XPU variant of the new base still writes the old name in its
        # tuple. Over the platform's files the bridge fails; over every file
        # of the package it would pass - that is the false pass the choice
        # of files prevents.
        self.assertEqual(cc.layer_type_verdict(BRIDGE_OF_THE_YML, [NEW_BASE])[0], "fail")
        self.assertEqual(cc.layer_type_verdict(BRIDGE_OF_THE_YML, [NEW_BASE, XPU_OF_THE_NEW_BASE])[0], "pass")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "vllm"
            make_tree(Path(tmp))
            pkg = root / "models" / "qwen4_exp"
            platform = cc.gate_files(str(root), "vllm.models.qwen4_exp")
            every = [str(p) for p in pkg.rglob("*.py")]
            self.assertEqual(cc.layer_type_verdict(BRIDGE_OF_THE_YML,
                                                   [Path(f).read_text() for f in platform])[0], "fail")
            self.assertEqual(cc.layer_type_verdict(BRIDGE_OF_THE_YML,
                                                   [Path(f).read_text() for f in every])[0], "pass")

    def test_the_quotes_matter(self):
        # a name inside a longer string or a comment word is not the code's spelling
        self.assertEqual(cc.layer_type_verdict(BRIDGE_OF_THE_YML, [NEW_BASE + "indexed_attention_qsa\n"])[0],
                         "fail")
        self.assertEqual(cc.layer_type_verdict(BRIDGE_RENAMED, ["f'{prefix}.indexed_attention'\n" + NEW_BASE])[0],
                         "pass")

    def test_nothing_to_compare(self):
        self.assertEqual(cc.layer_type_verdict(["full_attention"] * 4, [NEW_BASE])[0], "undecided")
        self.assertEqual(cc.layer_type_verdict([], [])[0], "undecided")

    def test_the_code_writes_none(self):
        status, message = cc.layer_type_verdict(BRIDGE_OF_THE_YML, ["layer_type in KNOWN\n"])
        self.assertEqual(status, "undecided")
        self.assertIn("writes none of the names", message)

    def test_the_counts_and_the_order(self):
        mixed = ["linear_attention", "qwen_sparse_attention", "linear_attention", "full_attention"]
        status, message = cc.layer_type_verdict(mixed, [NEW_BASE])
        self.assertEqual(status, "fail")
        self.assertIn("linear_attention x2, qwen_sparse_attention x1, full_attention x1", message)


if __name__ == "__main__":
    unittest.main()
