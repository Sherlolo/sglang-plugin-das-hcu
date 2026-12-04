from inspect import signature

from hcu_sglang import configs, jit_overlay_loader, server_args
from hcu_sglang.kernel_compat import around_moe_route_radix_covered
from hcu_sglang.layers.attention.current_dsa.flashmla_backend import DSAFlashMLAMetadata, get_flashmla_op
from hcu_sglang.layers.quantization import registry
from sglang.srt.plugins.hook_registry import HookRegistry, HookType


def _flashmla_operation(name):
    operation = get_flashmla_op(name, is_hcu=True)
    accepts_kv_format = "kv_format" in signature(operation).parameters

    def run(self, **kwargs):
        if name == "flash_mla_with_kvcache":
            from hcu_sglang.kimi31_graph_compat import validate_sparse_scheduler
            validate_sparse_scheduler(kwargs)
        if name == "flash_mla_with_kvcache" and not accepts_kv_format:
            kv_format = kwargs.pop("kv_format", "V32")
            if kv_format != "V32":
                raise ValueError(f"HCU FlashMLA requires V32 KV format, got {kv_format}")
        return operation(**kwargs)

    return run


def _init_nccl_gather(original, self, max_tokens, *, enabled=True, skip_entry_sync=False):
    return original(self, max_tokens, enabled=False, skip_entry_sync=skip_entry_sync)


def _warm_blas_before_load(self):
    import torch
    import logging
    import os
    budget_gib = float(os.environ.get("KIMI_DEVICE_BUDGET_GIB", "96"))
    total = torch.cuda.get_device_properties(self.gpu_id).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., budget_gib * (1 << 30) / total), self.gpu_id)
    logging.getLogger(__name__).info("Kimi device budget %.2f GiB; physical %.2f GiB; Torch allocator cap applied", budget_gib, total / (1 << 30))
    with torch.inference_mode():
        x = torch.ones((16, 16), device=f"cuda:{self.gpu_id}", dtype=torch.bfloat16)
        torch.mm(x, x)
        out = torch.empty((16, 16), device=x.device, dtype=torch.float32)
        torch.mm(x, x, out=out, out_dtype=torch.float32)
        torch.cuda.synchronize(self.gpu_id)
        del x, out
        torch.cuda.empty_cache()
    logging.getLogger(__name__).info("Kimi early BLAS handle warmup complete before weight allocation")


def register_hooks():
    from hcu_sglang.kimi31_kda_hipc import register_hooks as register_kda_hipc
    register_kda_hipc()
    import os
    os.environ.setdefault("SGLANG_W4A8_TPMOE_BACKEND", "aiter")
    from hcu_sglang.kimi31_graph_compat import register_hooks as register_graph_compat
    register_graph_compat()
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
        _warm_blas_before_load, HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.kernels.ops.moe.moe_route_radix.covered",
        around_moe_route_radix_covered,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer.__init__",
        _init_nccl_gather,
        HookType.AROUND,
    )
    jit_overlay_loader.register_hooks()
    configs.register_hooks()
    server_args.register()
    registry.register_hooks()
    registry.install_quantization_method()
    from hcu_sglang.layers.quantization import compressed_int8
    compressed_int8.register_hooks()
    from hcu_sglang import kimi31_flashkda
    kimi31_flashkda.register_hooks()

    import os
    if os.environ.get("HCU_KIMI31_DEEPEP") == "1":
        from hcu_sglang.kimi31_ep_moe import register_hooks as register_ep
        register_ep()
        from hcu_sglang import deepep_graph
        deepep_graph.register_hooks()
    elif os.environ.get("HCU_KIMI31_ETP") == "1":
        from hcu_sglang.kimi31_ep_moe import register_etp_hooks
        register_etp_hooks()

    from hcu_sglang import kimi31_communication
    kimi31_communication.register_hooks()

    from hcu_sglang import kimi31_moe_align
    kimi31_moe_align.register_hooks()

    from hcu_sglang import kimi31_topk
    kimi31_topk.register_hooks()

    from hcu_sglang import kimi31_fusions
    kimi31_fusions.register_hooks()

    from hcu_sglang import kimi31_shared_tp
    kimi31_shared_tp.register_hooks()

    from hcu_sglang import kimi31_mqa
    kimi31_mqa.register_hooks()
    from hcu_sglang import kimi31_sparse_prefill
    kimi31_sparse_prefill.register_hooks()

    from hcu_sglang.kimi31_dspark import register_hooks as register_dspark
    register_dspark()

    from hcu_sglang.kimi31_diagnostics import register_hooks as register_diagnostics
    register_diagnostics()

    from hcu_sglang.kimi31_dcp import register_hooks as register_dcp
    register_dcp()

    backend = "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend"
    HookRegistry.register(
        "sglang.srt.layers.attention.dsa_backend.DSAFlashMLAMetadata",
        DSAFlashMLAMetadata, HookType.REPLACE,
    )
    for name in ("flash_mla_sparse_fwd", "flash_mla_with_kvcache", "get_mla_metadata"):
        HookRegistry.register(f"{backend}._call_{name}", _flashmla_operation(name), HookType.REPLACE)

    from hcu_sglang.kimi31_flat_dp import register_hooks as register_flat_dp
    register_flat_dp()

    if os.environ.get("HCU_KIMI31_QUALITY_FIXTURE") == "1":
        from hcu_sglang import kimi31_quality_fixture
        kimi31_quality_fixture.register_hooks()

    from hcu_sglang import kimi31_decode_lightop
    kimi31_decode_lightop.register_hooks()
