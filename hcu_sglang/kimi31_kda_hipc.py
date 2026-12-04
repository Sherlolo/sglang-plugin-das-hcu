# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import functools
import importlib.util
import logging
import os
from pathlib import Path

_log = logging.getLogger(__name__)
_seen = set()
_audits = {}


@functools.lru_cache(maxsize=1)
def _native():
    path = Path(os.environ['HCU_KIMI31_KDA_HIPC_LIBRARY']).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location('_flash_kda', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=8)
def _gfx938(index):
    import torch
    return getattr(torch.cuda.get_device_properties(index), "gcnArchName", "").startswith("gfx938")


def _audit_record(expected, actual, expected_state, actual_state):
    import json
    import math
    import threading
    import time
    import torch
    directory = Path(os.environ['HCU_KIMI31_KDA_HIPC_AUDIT_DIR'])
    index = actual.device.index
    if index not in _audits:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('KDA shadow audit requires an eager warmup before Graph capture')
        metrics = torch.zeros(3, device=actual.device, dtype=torch.float32)
        context = dict(metrics=metrics, captured=False)
        _audits[index] = context
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        directory.mkdir(parents=True, exist_ok=True)
        def flush():
            while not (directory / 'flush').exists():
                time.sleep(1)
            torch.cuda.set_device(index)
            torch.cuda.synchronize()
            values = metrics.cpu().tolist()
            report = dict(rank=rank, device=index, pid=os.getpid(), graph_captured=context['captured'],
                          output_error_ratio=values[0], state_error_ratio=values[1], calls=values[2],
                          passed=values[2] > 0 and all(math.isfinite(v) and v <= 1 for v in values[:2]),
                          library=os.environ['HCU_KIMI31_KDA_HIPC_LIBRARY'])
            (directory / f'rank{rank}-pid{os.getpid()}.json').write_text(json.dumps(report, indent=2))
        threading.Thread(target=flush, daemon=True).start()
    context = _audits[index]
    context['captured'] |= torch.cuda.is_current_stream_capturing()
    output_ratio = ((actual.float() - expected.float()).abs() / (.002 + .02 * expected.float().abs())).amax()
    atol, rtol = (.002, .02) if actual_state.dtype == torch.bfloat16 else (2e-5, 2e-4)
    state_ratio = ((actual_state.float() - expected_state.float()).abs() / (atol + rtol * expected_state.float().abs())).amax()
    torch.maximum(context['metrics'][:2], torch.stack((output_ratio, state_ratio)), out=context['metrics'][:2])
    context['metrics'][2].add_(1)


def around_packed_decode(original, self, mixed_qkv, a, b, **kwargs):
    import torch
    state = kwargs.get('ssm_states')
    indices = kwargs.get('cache_indices')
    al = kwargs.get('A_log')
    dt = kwargs.get('dt_bias')
    heads = kwargs.get('num_v_heads')
    dim = kwargs.get('head_v_dim')
    lower = kwargs.get('lower_bound')
    batch = mixed_qkv.shape[0]
    ring = any(kwargs.get(key) is not None for key in (
        'replayssm_d', 'replayssm_k', 'replayssm_g', 'replayssm_write_pos', 'replayssm_force_flush'))
    supported = (
        torch.version.hip is not None and mixed_qkv.is_cuda and _gfx938(mixed_qkv.device.index)
        and mixed_qkv.ndim == 2 and heads == 24 and dim == 128
        and mixed_qkv.shape[1] == 3 * heads * dim
        and mixed_qkv.stride(1) == 1 and mixed_qkv.stride(0) >= 3 * heads * dim
        and mixed_qkv.dtype == torch.bfloat16 and not ring
        and all(t is not None and t.device == mixed_qkv.device and t.is_contiguous()
                for t in (indices, al, dt))
        and all(t is not None and t.device == mixed_qkv.device for t in (state, a, b))
        and a.dtype == b.dtype == mixed_qkv.dtype
        and a.numel() == batch * heads * dim and b.numel() == batch * heads
        and a.stride(-1) == b.stride(-1) == 1
        and state.ndim == 4 and tuple(state.shape[1:]) == (heads, dim, dim)
        and state.stride(3) == 1 and state.stride(2) == dim and state.stride(1) == dim * dim
        and state.stride(0) >= heads * dim * dim
        and state.stride(0) % 8 == 0
        and state.dtype in (torch.float32, torch.bfloat16)
        and state.data_ptr() % (8 * state.element_size()) == 0
        and indices.ndim == 1 and indices.numel() == batch and indices.dtype in (torch.int32, torch.int64)
        and al.dtype == dt.dtype == torch.float32 and al.numel() == heads
        and dt.numel() == heads * dim
        and (lower is None or isinstance(lower, (int, float)))
    )
    if not supported:
        key = ('fallback', tuple(mixed_qkv.shape), str(mixed_qkv.dtype))
        if key not in _seen:
            _seen.add(key)
            _log.info('Kimi31 KDA HIPC fallback shape=%s dtype=%s hip=%s arch=%s heads=%s dim=%s lower=%r ring=%s metadata=%s',
                      tuple(mixed_qkv.shape), mixed_qkv.dtype, torch.version.hip,
                      getattr(torch.cuda.get_device_properties(mixed_qkv.device.index), "gcnArchName", "") if torch.version.hip is not None and mixed_qkv.is_cuda else None,
                      heads, dim, lower, ring,
                      {name: None if tensor is None else (tuple(tensor.shape), str(tensor.dtype), tuple(tensor.stride()), str(tensor.device))
                       for name, tensor in [('x', mixed_qkv), ('a', a), ('b', b), ('state', state), ('indices', indices), ('al', al), ('dt', dt)]})
        return original(self, mixed_qkv, a, b, **kwargs)
    out = mixed_qkv.new_empty((batch, 1, heads, dim))
    audit = bool(os.environ.get('HCU_KIMI31_KDA_HIPC_AUDIT_DIR')) and batch > 0
    if audit:
        shadow = state.clone()
        shadow_kwargs = dict(kwargs, ssm_states=shadow, cache_indices=indices.masked_fill(indices == 0, -1))
        expected = original(self, mixed_qkv, a, b, **shadow_kwargs)
    if batch:
        tile_setting = os.environ.get('HCU_KIMI31_KDA_HIPC_TILE', '32')
        tile = (16 if state.dtype == torch.float32 or batch in (1, 4) else 32) if tile_setting == 'auto' else int(tile_setting)
        _native()._packed_decode_reserved_zero(mixed_qkv, a.reshape(batch, -1), b.reshape(batch, -1),
                                al.reshape(-1), dt.reshape(-1), state, indices, out,
                                kwargs['scale'], 0.0 if lower is None else lower,
                                lower is not None, tile)
        key = ('hit', batch, tile, str(state.dtype))
        if key not in _seen:
            _seen.add(key)
            _log.info('Kimi31 KDA HIPC packed_decode selected batch=%d heads=%d tile=%d state=%s library=%s',
                      batch, heads, tile, state.dtype, os.environ['HCU_KIMI31_KDA_HIPC_LIBRARY'])
    if audit:
        _audit_record(expected, out.transpose(0, 1), shadow, state)
    return out.transpose(0, 1)


def around_target_verify(original, self, A_log, dt_bias, q, k, v, a, b, **kwargs):
    import torch
    state = kwargs.get('ssm_states')
    indices = kwargs.get('cache_indices')
    cu = kwargs.get('query_start_loc')
    snapshots = kwargs.get('intermediate_states_buffer')
    snapshot_indices = kwargs.get('intermediate_state_indices')
    steps = kwargs.get('cache_steps')
    lower = kwargs.get('lower_bound')
    total = q.shape[1] if q.ndim == 4 else 0
    heads = q.shape[2] if q.ndim == 4 else 0
    ring = kwargs.get('cache_ring', False) or any(kwargs.get(key) is not None for key in (
        'replayssm_rawv', 'replayssm_rawk', 'replayssm_g', 'replayssm_beta', 'ring_indices'))
    supported = (
        torch.version.hip is not None and q.is_cuda and _gfx938(q.device.index)
        and q.ndim == 4 and q.shape[0] == 1 and heads == 24 and q.shape[-1] == 128
        and all(t.shape == q.shape and t.dtype == torch.bfloat16 and t.device == q.device
                and t.stride(-1) == 1 and t.stride(-2) == 128 and t.stride(1) >= heads * 128
                for t in (q, k, v))
        and not ring and kwargs.get('retrieve_parent_token') is None
        and all(t is not None and t.device == q.device and t.is_contiguous()
                for t in (a, b, A_log, dt_bias, state, indices, cu, snapshots, snapshot_indices))
        and a.dtype == b.dtype == q.dtype and a.numel() == total * heads * 128
        and b.numel() == total * heads
        and A_log.dtype == dt_bias.dtype == torch.float32 and A_log.numel() == heads
        and dt_bias.numel() == heads * 128
        and state.ndim == 4 and tuple(state.shape[1:]) == (heads, 128, 128)
        and state.dtype in (torch.float32, torch.bfloat16)
        and snapshots.ndim == 5 and tuple(snapshots.shape[2:]) == (heads, 128, 128)
        and snapshots.dtype == state.dtype
        and indices.ndim == snapshot_indices.ndim == cu.ndim == 1
        and indices.dtype in (torch.int32, torch.int64) and snapshot_indices.dtype == indices.dtype
        and indices.numel() == snapshot_indices.numel() and cu.numel() == indices.numel() + 1
        and cu.dtype == torch.int32 and (indices.numel() > 0 or total == 0)
        and isinstance(steps, int) and 0 < steps <= snapshots.shape[1]
        and (lower is None or isinstance(lower, (int, float)))
    )
    if not supported:
        key = ('verify_fallback', tuple(q.shape), str(q.dtype), ring)
        if key not in _seen:
            _seen.add(key)
            _log.info('Kimi31 KDA HIPC target_verify fallback shape=%s dtype=%s ring=%s',
                      tuple(q.shape), q.dtype, ring)
        return original(self, A_log, dt_bias, q, k, v, a, b, **kwargs)
    out = v.new_empty(tuple(v.shape))
    if total:
        tile = int(os.environ.get('HCU_KIMI31_KDA_HIPC_VERIFY_TILE', '32'))
        _native().target_verify(q, k, v, a.reshape(total, heads * 128), b.reshape(total, heads),
                                A_log.reshape(-1), dt_bias.reshape(-1), state, indices, cu,
                                snapshots, snapshot_indices, out, 128 ** -0.5,
                                0.0 if lower is None else lower, lower is not None, tile)
        key = ('verify_hit', total, indices.numel(), tile, str(state.dtype))
        if key not in _seen:
            _seen.add(key)
            _log.info('Kimi31 KDA HIPC target_verify selected tokens=%d sequences=%d heads=%d tile=%d state=%s library=%s',
                      total, indices.numel(), heads, tile, state.dtype,
                      os.environ['HCU_KIMI31_KDA_HIPC_LIBRARY'])
    return out


def register_hooks():
    if os.environ.get('HCU_KIMI31_KDA_HIPC') != '1':
        return
    if not os.environ.get('HCU_KIMI31_KDA_HIPC_LIBRARY'):
        raise ValueError('HCU_KIMI31_KDA_HIPC_LIBRARY is required for native KDA')
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(
        'sglang.srt.layers.attention.linear.kernels.kda_triton.TritonKDAKernel.packed_decode',
        around_packed_decode, HookType.AROUND,
    )
    if os.environ.get('HCU_KIMI31_KDA_HIPC_VERIFY') == '1':
        HookRegistry.register(
            'sglang.srt.layers.attention.linear.kernels.kda_triton.TritonKDAKernel.target_verify',
            around_target_verify, HookType.AROUND,
        )
