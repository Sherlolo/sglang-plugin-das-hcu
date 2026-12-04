import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('kimi31_kda_hipc_under_test', Path(__file__).parents[1] / 'hcu_sglang/kimi31_kda_hipc.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


class Tensor:
    def __init__(self, shape, dtype='bf16'):
        self.shape = shape
        self.dtype = dtype
        self.device = types.SimpleNamespace(index=0)
        self.is_cuda = True
    @property
    def ndim(self):
        return len(self.shape)
    def numel(self):
        import math
        return math.prod(self.shape)
    def data_ptr(self):
        return 1024
    def element_size(self):
        return 2 if self.dtype == "bf16" else 4
    def stride(self, dim=None):
        import math
        if dim is None:
            return tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))
        return math.prod(self.shape[dim % len(self.shape) + 1:])
    def is_contiguous(self):
        return True
    def new_empty(self, shape):
        return Tensor(shape, self.dtype)
    def reshape(self, *shape):
        return self
    def transpose(self, a, b):
        shape = list(self.shape)
        shape[a], shape[b] = shape[b], shape[a]
        return Tensor(tuple(shape), self.dtype)


class NativeKDAContracts(unittest.TestCase):
    def setUp(self):
        M._seen.clear()
        M._audits.clear()
    def test_disabled_does_not_import_runtime_or_native(self):
        with patch.dict(os.environ, {'HCU_KIMI31_KDA_HIPC': '0'}), patch.object(M, '_native', side_effect=AssertionError):
            M.register_hooks()
    def test_enabled_requires_explicit_library(self):
        with patch.dict(os.environ, {'HCU_KIMI31_KDA_HIPC': '1', 'HCU_KIMI31_KDA_HIPC_LIBRARY': ''}):
            with self.assertRaises(ValueError):
                M.register_hooks()
    def test_valid_consumer_keeps_state_and_indices_and_output_layout(self):
        x, a, b = Tensor((2, 9216)), Tensor((2, 3072)), Tensor((2, 24))
        kwargs = dict(ssm_states=Tensor((16, 24, 128, 128)), cache_indices=Tensor((2,), 'i64'), A_log=Tensor((24,), 'f32'), dt_bias=Tensor((3072,), 'f32'), num_v_heads=24, head_v_dim=128, scale=128**-.5, lower_bound=-5.)
        for t in [a,b,*[kwargs[k] for k in ['ssm_states','cache_indices','A_log','dt_bias']]]:
            t.device=x.device
        torch = types.SimpleNamespace(version=types.SimpleNamespace(hip='7.2'), cuda=types.SimpleNamespace(get_device_properties=lambda index:types.SimpleNamespace(gcnArchName='gfx938')), bfloat16='bf16', float32='f32', int32='i32', int64='i64')
        calls=[]
        native=types.SimpleNamespace(_packed_decode_reserved_zero=lambda *args:calls.append(args))
        with patch.dict(sys.modules, {'torch':torch}), patch.dict(os.environ, {'HCU_KIMI31_KDA_HIPC_LIBRARY':'/immutable/candidate.so'}), patch.object(M,'_gfx938',return_value=True), patch.object(M,'_native',return_value=native):
            out=M.around_packed_decode(lambda *a,**k:self.fail('eligible fallback'), object(),x,a,b,**kwargs)
            self.assertEqual(out.shape,(1,2,24,128))
            self.assertIs(calls[0][5],kwargs['ssm_states'])
            self.assertIs(calls[0][6],kwargs['cache_indices'])
            kwargs['replayssm_d']=object()
            marker=object()
            self.assertIs(M.around_packed_decode(lambda *a,**k:marker,object(),x,a,b,**kwargs),marker)
            self.assertEqual(len(calls),1)
    def test_unsupported_arch_preserves_effective_original(self):
        torch=types.SimpleNamespace(version=types.SimpleNamespace(hip=None))
        x=Tensor((2,9216));marker=object()
        with patch.dict(sys.modules,{'torch':torch}),patch.object(M,'_native',side_effect=AssertionError):
            self.assertIs(M.around_packed_decode(lambda *a,**k:marker,object(),x,Tensor((2,3072)),Tensor((2,24))),marker)
    def test_verify_preserves_source_and_snapshot_ownership_and_tree_fallback(self):
        q, k, v = [Tensor((1, 11, 24, 128)) for _ in range(3)]
        a, b = Tensor((1, 11, 3072)), Tensor((1, 11, 24))
        al, dt = Tensor((24,), 'f32'), Tensor((3072,), 'f32')
        kwargs = dict(ssm_states=Tensor((10, 24, 128, 128)), cache_indices=Tensor((4,), 'i64'), query_start_loc=Tensor((5,), 'i32'), intermediate_states_buffer=Tensor((10, 6, 24, 128, 128)), intermediate_state_indices=Tensor((4,), 'i64'), cache_steps=4, retrieve_parent_token=None, lower_bound=-5.)
        for t in [k, v, a, b, al, dt, *[x for x in kwargs.values() if isinstance(x, Tensor)]]:
            t.device = q.device
        torch = types.SimpleNamespace(version=types.SimpleNamespace(hip='7.2'), cuda=types.SimpleNamespace(get_device_properties=lambda index:types.SimpleNamespace(gcnArchName='gfx938')), bfloat16='bf16', float32='f32', int32='i32', int64='i64')
        calls = []
        native = types.SimpleNamespace(target_verify=lambda *args:calls.append(args))
        with patch.dict(sys.modules, {'torch':torch}), patch.dict(os.environ, {'HCU_KIMI31_KDA_HIPC_LIBRARY':'/immutable/candidate.so'}), patch.object(M, '_gfx938', return_value=True), patch.object(M, '_native', return_value=native):
            out = M.around_target_verify(lambda *a, **k:self.fail('eligible fallback'), object(), al, dt, q, k, v, a, b, **kwargs)
            self.assertEqual(out.shape, (1, 11, 24, 128))
            self.assertIs(calls[0][7], kwargs['ssm_states'])
            self.assertIs(calls[0][10], kwargs['intermediate_states_buffer'])
            marker = object()
            kwargs['retrieve_parent_token'] = object()
            self.assertIs(M.around_target_verify(lambda *a, **k:marker, object(), al, dt, q, k, v, a, b, **kwargs), marker)
            kwargs['retrieve_parent_token'] = None
            kwargs['cache_ring'] = True
            self.assertIs(M.around_target_verify(lambda *a, **k:marker, object(), al, dt, q, k, v, a, b, **kwargs), marker)
            self.assertEqual(len(calls), 1)

if __name__ == '__main__':
    unittest.main()
