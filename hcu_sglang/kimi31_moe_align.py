import logging
import os


_logged_routes = set()


def should_use_lightop_align(topk_ids, num_experts, block_size):
    if os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN") != "1":
        if os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN_STRICT") == "1":
            raise RuntimeError("Strict LightOp align requires HCU_KIMI31_LIGHTOP_MOE_ALIGN=1")
        return False
    max_lanes = int(os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN_MAX_LANES", "1024"))
    if max_lanes < 1:
        raise ValueError("HCU_KIMI31_LIGHTOP_MOE_ALIGN_MAX_LANES must be positive")
    verified_max_lanes = 32768 if num_experts == 225 else 1024
    supported_block = block_size in (16, 64) or (
        num_experts == 225 and block_size == 48
    )
    selected = (num_experts in (225, 449, 897) and supported_block
                and (0 < topk_ids.numel() <= min(max_lanes, verified_max_lanes)
                     or (num_experts == 225 and topk_ids.numel() == 0)))
    if not selected and os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN_STRICT") == "1":
        raise RuntimeError(f"Unqualified LightOp align shape: E={num_experts} block={block_size} lanes={topk_ids.numel()}")
    route = (topk_ids.numel(), num_experts, block_size, selected)
    if route not in _logged_routes:
        logging.getLogger(__name__).info(
            "Kimi31 MoE align=%s lanes=%d experts=%d block=%d verified_max_lanes=%d",
            "LightOp" if selected else "baseline", *route[:3], verified_max_lanes,
        )
        _logged_routes.add(route)
    return selected


def align_hcu_tokens(original, topk_ids, num_experts, block_size,
                     sorted_ids, expert_ids, num_tokens_post_pad):
    args = (topk_ids, num_experts, block_size, sorted_ids, expert_ids,
            num_tokens_post_pad)
    if not should_use_lightop_align(topk_ids, num_experts, block_size):
        if os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN_STRICT") == "1":
            raise RuntimeError(f"Unqualified LightOp align shape: E={num_experts} block={block_size} lanes={topk_ids.numel()}")
        return original(*args)
    from lightop import moe

    if num_experts == 225 and (topk_ids.numel() == 0 or (block_size == 48 and topk_ids.numel() <= 256)):
        routing = getattr(moe, "routing", None)
        if not getattr(routing, "MOE_ALIGN_SUPPORTS_SMALL_BLOCK48", False):
            from lightop_align_private import moe_align_block_size_out
            return moe_align_block_size_out(*args)

    align_op = getattr(moe, "moe_align_block_size_out", None)
    if align_op is None:
        align_op = moe.moe_align_block_size
    return align_op(*args, None, None, None, False, True)


def around_boltop_align(original, topk_ids, block_size, num_experts, expert_map=None):
    if not should_use_lightop_align(topk_ids, num_experts, block_size):
        if os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN_STRICT") == "1":
            raise RuntimeError(f"Unqualified LightOp align shape: E={num_experts} block={block_size} lanes={topk_ids.numel()}")
        return original(topk_ids, block_size, num_experts, expert_map)
    import torch

    count = topk_ids.numel()
    capacity = ((count + num_experts * (block_size - 1) + 3) // 4) * 4
    sorted_ids = torch.full((capacity,), count, dtype=torch.int32, device=topk_ids.device)
    expert_ids = torch.zeros(((capacity + block_size - 1) // block_size,),
                             dtype=torch.int32, device=topk_ids.device)
    padded = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    align_hcu_tokens(None, topk_ids, num_experts, block_size, sorted_ids, expert_ids, padded)
    if expert_map is not None:
        expert_ids = expert_map[expert_ids]
    return sorted_ids, expert_ids, padded


def register_hooks():
    if os.environ.get("HCU_KIMI31_LIGHTOP_MOE_ALIGN") != "1":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "boltops.fused_moe.triton.fused_moe.moe_align_block_size",
        around_boltop_align, HookType.AROUND,
    )
