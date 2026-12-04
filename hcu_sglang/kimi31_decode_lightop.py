import logging
import os
from contextvars import ContextVar
from functools import cache

import torch

logger = logging.getLogger(__name__)
_active = ContextVar("kimi31_lightop_decode_active", default=False)
_packed = "_kimi31_lightop_decode_weight"
_ops_by_projection = {
    "fused_qkvg_proj": ((6144, 7168), (24, 32, 48), "kimi_qkvg_decode"),
    "o_proj": ((7168, 1536), (4, 6, 8, 12, 24, 32), "kimi_kda_output_decode"),
}


@cache
def _ops():
    from lightop import attention, gemm_ops, moe
    return attention, gemm_ops, moe


@cache
def _hit(name, shape):
    logger.info("Kimi LightOp decode hit %s M=%s", name, shape)


def around_model(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    mode = forward_batch.forward_mode
    token = _active.set(mode.is_decode() or mode.is_target_verify())
    try:
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _active.reset(token)


def pack_model(_result, runner):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention

    _, gemm, _ = _ops()
    count = dict.fromkeys(_ops_by_projection, 0)
    nbytes = 0
    with torch.inference_mode():
        for module in runner.model.modules():
            if not isinstance(module, KimiK3DeltaAttention):
                continue
            for attr, (shape, rows, name) in _ops_by_projection.items():
                layer = getattr(module, attr, None)
                weight = getattr(layer, "weight", None)
                if (weight is None or type(layer.quant_method) is not UnquantizedLinearMethod
                        or tuple(weight.shape) != shape or weight.dtype != torch.bfloat16
                        or not weight.is_cuda or not weight.is_contiguous()):
                    continue
                packed = getattr(gemm, f"{name}_pack_weight")(weight)
                setattr(layer, _packed, (packed, rows, name))
                count[attr] += 1
                nbytes += packed.nbytes
    logger.info("Kimi LightOp packed projection counts %s, %.2f GiB", count, nbytes / 2**30)


def around_linear(original, self, layer, x, bias=None):
    packed = getattr(layer, _packed, None) if _active.get() else None
    if (packed is None or bias is not None or x.ndim != 2 or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.shape[0] not in packed[1] or x.data_ptr() % 16):
        return original(self, layer, x, bias)
    _hit(packed[2], x.shape[0])
    return getattr(_ops()[1], packed[2])(x, packed[0])


def around_residual(original, prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps,
                    *, addend=None, prefix_out=None, write_prefix=False):
    m = prefix_sum.size(0)
    if _active.get() and 0 < m <= 64:
        if ow is None:
            selected = addend is None and not write_prefix and 4 <= nvb <= 8
        elif addend is not None:
            selected = nvb in (5, 6)
        else:
            selected = not write_prefix and ((nvb == 5 and m != 32) or (nvb == 6 and m < 32))
        if selected:
            ops = _ops()[0]
            args = (prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps)
            opts = dict(addend=addend, prefix_out=prefix_out, write_prefix=write_prefix)
            if ops.supports_kimi_attn_residual(*args, **opts):
                _hit("attention_residual", m)
                return ops.kimi_attn_residual_out(*args, **opts)
    return original(prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps,
                    addend=addend, prefix_out=prefix_out, write_prefix=write_prefix)


def around_router(original, hidden_states, gating_output, correction_bias,
                  topk, renormalize, num_expert_group=None, topk_group=None,
                  num_fused_shared_experts=0, routed_scaling_factor=None,
                  apply_routed_scaling_factor_on_output=False):
    m = gating_output.size(0)
    if (_active.get() and 0 < m <= 256 and topk == 16 and renormalize
            and num_expert_group == topk_group == 1 and num_fused_shared_experts == 0
            and gating_output.ndim == 2 and gating_output.size(1) == 896
            and gating_output.dtype in (torch.float32, torch.bfloat16)
            and gating_output.is_cuda and gating_output.is_contiguous()
            and correction_bias.shape == (896,) and correction_bias.device == gating_output.device
            and correction_bias.dtype == torch.float32 and correction_bias.is_contiguous()):
        _hit("moe_router", m)
        weights, ids = _ops()[2].moe_fused_gate(
            gating_output, correction_bias, 1, 1, 16, 0,
            1.0 if routed_scaling_factor is None else routed_scaling_factor,
            bool(apply_routed_scaling_factor_on_output))
        return weights, ids
    return original(hidden_states, gating_output, correction_bias, topk, renormalize,
                    num_expert_group, topk_group, num_fused_shared_experts,
                    routed_scaling_factor, apply_routed_scaling_factor_on_output)


def register_hooks():
    if os.environ.get("HCU_KIMI31_DECODE_BACKEND", "default") != "lightop":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    _ops()
    around_hooks = (
        ("sglang.srt.models.kimi_k3.KimiK3LinearModel.forward", around_model),
        ("sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply", around_linear),
        ("hcu_sglang.kernels.kimi31.attn_res_hip.attn_res_hip", around_residual),
        ("sglang.srt.layers.moe.topk.biased_grouped_topk", around_router),
    )
    for target, hook in around_hooks:
        HookRegistry.register(target, hook, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model",
                          pack_model, HookType.AFTER)
