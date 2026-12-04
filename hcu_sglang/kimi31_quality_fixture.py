import ctypes
import hashlib
import logging
import os


_PREFIX = 'kimi1202-quality-'
_DATA_FIELDS = (
    'output_ids', 'cached_tokens', 'output_token_logprobs_val', 'output_token_logprobs_idx',
    'output_top_logprobs_val', 'output_top_logprobs_idx', 'output_topk_p', 'output_topk_index',
    'output_hidden_states', 'output_token_sampling_mask_len', 'output_token_sampling_mask_idx',
    'output_token_sampling_logprobs', 'output_customized_info', 'output_customized_info_len',
)


def enabled():
    return os.environ.get('HCU_KIMI31_QUALITY_FIXTURE', '0') == '1'


def quality(req):
    return str(req.rid).startswith(_PREFIX)


def _executor(queue):
    worker = queue.scheduler.draft_worker
    executor = getattr(worker, '_verify_executor', None)
    if executor is None or executor._simulated_acc_len_rng is None:
        raise RuntimeError('Quality fixture requires DSpark simulated acceptance RNG')
    return executor


def _validate(queue, req, restore=False):
    from sglang.srt.runtime_context import get_disagg, get_parallel
    p, d = get_parallel(), get_disagg()
    backend = getattr(queue.transfer_backend, 'value', queue.transfer_backend)
    if (p.tp_size != 32 or p.attn_dp_size != 4 or p.attn_cp_size != 1 or p.moe_ep_size != 4
            or d.disaggregation_mode != 'decode' or str(backend).lower() != 'fake'
            or req.bootstrap_host != '2.2.2.2'):
        raise RuntimeError('Quality fixture only supports fixed TP32 DP4 CP1 EP4 fake-PD decode')
    if quality(req) and req.sampling_params.top_k > 1:
        raise RuntimeError('Quality fixture only qualifies greedy requests')
    running = queue.scheduler.running_batch.reqs
    if (any(quality(r) for r in running) if restore else bool(running)):
        raise RuntimeError('Quality fixture refuses a conflicting local running request')
    groups = [queue.scheduler.waiting_queue, queue.queue,
              getattr(queue, 'pending_reqs', ()), queue.retracted_queue,
              queue.held_rebootstrap_reqs, queue.transfer_queue.queue,
              getattr(queue.transfer_queue, '_deferred_releases', ())]
    for group in groups:
        requests = (getattr(item, 'req', item) for item in group)
        if any(quality(r) if restore else r is not req for r in requests):
            raise RuntimeError('Quality fixture refuses another local pending request')
    for entry in getattr(queue, '_pending_publish', ()):
        if (quality(entry.decode_req.req) if restore else entry.decode_req.req is not req):
            raise RuntimeError('Quality fixture refuses another pending publish request')
    if getattr(queue.scheduler, 'enable_hisparse', False):
        raise RuntimeError('Quality fixture has not qualified HiSparse host buffers')


def _ranges(queue):
    pools = [('target', queue.token_to_kv_pool)]
    draft = queue.draft_token_to_kv_pool
    runner = getattr(queue.scheduler.draft_worker, 'draft_model_runner', None)
    owned_draft = getattr(runner, 'token_to_kv_pool', None)
    if draft is None and owned_draft is None:
        raise RuntimeError('Quality fixture cannot locate owned draft KV pool')
    pools += [('draft', draft), ('draft-owned', owned_draft)]
    ranges, seen = [], set()
    def add(label, owner, method):
        fn = getattr(owner, method, None)
        if fn is None:
            return
        pointers, lengths, items = fn()
        if not (len(pointers) == len(lengths) == len(items)):
            raise RuntimeError('Invalid native buffer-info protocol lengths')
        for pointer, length in zip(pointers, lengths):
            pointer, length = int(pointer), int(length)
            if length < 0 or (length and pointer <= 0):
                raise RuntimeError('Invalid owned native buffer range')
            if length and (pointer, length) not in seen:
                ranges.append((label + '.' + method, pointer, length));seen.add((pointer, length))
    for label, pool in pools:
        if pool is None:
            continue
        if not callable(getattr(pool, 'get_contiguous_buf_infos', None)):
            raise RuntimeError('Quality fixture KV pool lacks native buffer-info protocol')
        add(label, pool, 'get_contiguous_buf_infos')
        add(label, pool, 'get_state_buf_infos')
        full = getattr(pool, 'full_kv_pool', None)
        if full is not None:
            add(label + '.full', full, 'get_state_buf_infos')
            add(label + '.full', full, 'get_compress_tail_buf_infos')
        add(label, pool, 'get_compress_tail_buf_infos')
        mamba = getattr(pool, 'mamba_pool', None)
        if mamba is not None:
            add(label + '.mamba', mamba, 'get_contiguous_buf_infos')
    if not ranges:
        raise RuntimeError('Quality fixture has no owned GPU data buffers')
    return ranges


def _zero_owned_scratch(queue):
    worker = queue.scheduler.draft_worker
    runner = getattr(worker, 'draft_model_runner', None)
    roots = [queue.token_to_kv_pool, queue.draft_token_to_kv_pool, getattr(runner, 'token_to_kv_pool', None)]
    seen = set()
    for pool in roots:
        if pool is None:
            continue
        mamba = getattr(pool, 'mamba_pool', None)
        cache = getattr(mamba, 'mamba_cache', None)
        for field in getattr(mamba, '_NON_TRANSFER_STATE_FIELDS', ()):
            value = getattr(cache, field, None)
            for tensor in value if isinstance(value, (list, tuple)) else (value,):
                if tensor is not None and id(tensor) not in seen:
                    if not getattr(tensor, 'is_cuda', False):
                        raise RuntimeError('Quality scratch owner is not a GPU tensor')
                    tensor.zero_();seen.add(id(tensor))
        full = getattr(pool, 'full_kv_pool', pool)
        for field in ('index_k_page_claims', 'index_k_dequant_workspace'):
            tensor = getattr(full, field, None)
            if tensor is not None and id(tensor) not in seen:
                if not getattr(tensor, 'is_cuda', False):
                    raise RuntimeError('Quality DSA scratch owner is not a GPU tensor')
                tensor.zero_();seen.add(id(tensor))


def _zero_ranges(ranges):
    import torch
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Quality fixture cannot reset state during capture')
    torch.cuda.synchronize()
    hip = ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
    op = hip.hipMemsetAsync
    op.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    op.restype = ctypes.c_int
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    for label, pointer, length in ranges:
        status = op(ctypes.c_void_p(pointer), 0, length, stream)
        if status:
            raise RuntimeError(f'hipMemsetAsync failed status={status} buffer={label}')
    torch.cuda.synchronize()


def _synchronize():
    import torch
    torch.cuda.synchronize()


def around_pre_alloc(original, queue, req, *args, **kwargs):
    if not enabled():
        return original(queue, req, *args, **kwargs)
    saved = getattr(queue, '_quality_fixture_rng_state', None)
    if not quality(req):
        if saved is not None:
            _validate(queue, req, restore=True)
            _executor(queue)._simulated_acc_len_rng.set_state(saved)
            offset = getattr(queue, '_quality_fixture_draft_offset', None)
            if offset is not None:
                queue.scheduler.draft_worker._proposer.noise.offset.copy_(offset)
                _synchronize()
                queue._quality_fixture_draft_offset = None
            queue._quality_fixture_rng_state = None
            logging.getLogger(__name__).info('Quality fixture restored performance acceptance RNG')
        return original(queue, req, *args, **kwargs)
    _validate(queue, req)
    ranges = _ranges(queue)
    executor = _executor(queue)
    proposer = queue.scheduler.draft_worker._proposer
    if saved is None:
        queue._quality_fixture_rng_state = executor._simulated_acc_len_rng.get_state()
        queue._quality_fixture_draft_offset = proposer.noise.offset.clone()
    server_seed = int(queue.scheduler.tp_worker.random_seed)
    seed = int.from_bytes(hashlib.blake2b(
        f'{server_seed}:{req.rid}'.encode(), digest_size=8, person=b'kimi-quality'
    ).digest(), 'little') & 0x7FFFFFFFFFFFFFFF
    _zero_ranges(ranges)
    _zero_owned_scratch(queue)
    proposer.noise.offset.zero_()
    _synchronize()
    executor._simulated_acc_len_rng.manual_seed(seed)
    logging.getLogger(__name__).info(
        'Quality fixture reset rid=%s seed=%d buffers=%d bytes=%d',
        req.rid, seed, len(ranges), sum(n for _, _, n in ranges),
    )
    return original(queue, req, *args, **kwargs)


def around_send_metadata(original, queue, decode_req, *args, **kwargs):
    result = original(queue, decode_req, *args, **kwargs)
    if not enabled() or not quality(decode_req.req):
        return result
    _validate(queue, decode_req.req)
    index = decode_req.metadata_buffer_index
    if index is None or index < 0:
        raise RuntimeError('Quality fixture metadata slot was not allocated')
    metadata = queue.metadata_buffers
    for name in _DATA_FIELDS:
        value = getattr(metadata, name, None)
        if value is not None:
            value[index].zero_()
    dsa = getattr(metadata, 'output_dsa_topk_indices', None)
    if dsa is not None:
        dsa[index].fill_(-1)
    _synchronize()
    logging.getLogger(__name__).info('Quality fixture reset fake metadata rid=%s slot=%d', decode_req.req.rid, index)
    return result


def register_hooks():
    if not enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    base = 'sglang.srt.disaggregation.decode.DecodePreallocQueue.'
    HookRegistry.register(base + '_pre_alloc', around_pre_alloc, HookType.AROUND)
    HookRegistry.register(base + '_send_kv_metadata', around_send_metadata, HookType.AROUND)
