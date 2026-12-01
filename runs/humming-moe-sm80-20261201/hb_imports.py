import os, sys, time
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
t0 = time.time()
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig, AutoAWQMoEMethod
from humming.schema import awq as awq_schema
from vllm import _custom_ops as ops
import inspect
print("imports ok in", round(time.time() - t0, 1), "s")
print("FusedMoEConfig init:", str(inspect.signature(FusedMoEConfig.__init__))[:700])
print("awq repack sig:", inspect.signature(ops.awq_marlin_moe_repack))
print("AWQWeightSchema._convert_humming:", inspect.signature(awq_schema.AWQWeightSchema._convert_humming))
cfg = VllmConfig()
print("VllmConfig ok; kernel_config.moe_backend =", getattr(cfg.kernel_config, "moe_backend", None))
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
print("FusedMoEKernel.apply:", inspect.signature(mk.FusedMoEKernel.apply))
