from types import ModuleType, SimpleNamespace
import sys
from unittest.mock import Mock
import ast
import os
from pathlib import Path

import pytest
import torch

from quant.hyworld_attention import attention, configure


@pytest.mark.parametrize('world_size', [1, 2])
def test_only_single_rank_bypasses_vae_gathers_and_shutdown_barrier(monkeypatch, world_size):
    from runners.common_io import destroy_process_group
    from runners.vae_runtime import configure_hyworld_vae

    class WanAttentionBlock(torch.nn.Module):
        def forward(self, x):
            return self.old_forward(x + 1)  # stand-in for distributed attention

        def old_forward(self, x):
            return x

    class Pipe:
        def __init__(self):
            self.vae = torch.nn.Module()
            self.vae.encoder = WanAttentionBlock()
            self.vae.decoder = WanAttentionBlock()
            self.vae.decode = self.vae.decoder.forward

    barrier, cleanup = Mock(), Mock()
    monkeypatch.setattr(torch.distributed, 'is_available', lambda: True)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: world_size)
    monkeypatch.setattr(torch.distributed, 'barrier', barrier)
    monkeypatch.setattr(torch.distributed, 'destroy_process_group', cleanup)
    monkeypatch.setattr(sys.modules[__name__], 'gather_results', Mock(), raising=False)
    monkeypatch.setattr('runners.vae_runtime.get_env', lambda key, default=None: default)
    runner = SimpleNamespace(pipe=Pipe())
    settings = configure_hyworld_vae(runner, SimpleNamespace(command='infer_tracer'))
    assert settings['enabled'] == (world_size == 1)
    for layer in (runner.pipe.vae.encoder, runner.pipe.vae.decoder):
        assert layer(0) == (0 if world_size == 1 else 1)
    destroy_process_group()
    assert barrier.call_count == (1 if world_size > 1 else 0)
    cleanup.assert_called_once_with()


@pytest.mark.parametrize('visible,expected', [('0', []), ('1,0', [1, 0]), (None, [0, 1, 2])])
def test_hyworld_startup_queries_only_visible_gpus(monkeypatch, visible, expected):
    path = Path(__file__).resolve().parents[1]/'third_party/model_backends/experiments/HY-WorldPlay/wan/platforms/cuda.py'
    platform = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'NvmlCudaPlatform')
    check = next(n for n in platform.body if isinstance(n, ast.FunctionDef) and n.name == 'log_warnings')
    check.decorator_list = []
    monkeypatch.delenv('CUDA_DEVICE_ORDER', raising=False)
    if visible is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    queried = []
    namespace = dict(os=os, pynvml=SimpleNamespace(nvmlDeviceGetCount=lambda: 3))
    exec(compile(ast.unparse(check), str(path), 'exec'), namespace)
    namespace['log_warnings'](SimpleNamespace(_get_physical_device_name=queried.append))
    assert queried == expected


@pytest.mark.parametrize('is_cache', [False, True])
def test_processor_keeps_sage_inplace_key_updates_out_of_live_cache(monkeypatch, is_cache):
    path = Path(__file__).resolve().parents[1]/'third_party/model_backends/experiments/HY-WorldPlay/wan/models/dits/arwan_w_action_w_mem_relative_rope.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)
               and n.name == 'CausalCameraPRopeWanAttnProcessor2_0')
    namespace = dict(torch=torch, os=os, F=torch.nn.functional,
                     prope_qkv=lambda q,k,v,**kw: (q,k,v,lambda x:x))
    exec(compile('from __future__ import annotations\n'+ast.unparse(cls), str(path), 'exec'), namespace)
    processor = namespace[cls.name]()
    processor._tracer_backend = 'sageattn'
    monkeypatch.setenv('WORLD_SIZE', '0')
    def inplace_attention(q, k, v, backend):
        assert backend == 'sageattn'
        k.add_(123)
        return q.clone()
    monkeypatch.setattr('quant.hyworld_attention.attention', inplace_attention)
    class Cache:
        def __init__(self):
            self.data = torch.randn(1, 2, 2, 8)
        def read(self, *args):
            return self.data  # Deliberately expose live storage.
        def write(self, start, end, value):
            self.data = value.clone()
    cache = dict(k=Cache(), v=Cache(), end_index=0 if is_cache else 2)
    original_key = cache['k'].data.clone()
    attn = SimpleNamespace(add_k_proj=None, heads=2, norm_q=None, norm_k=None,
                           to_q=torch.nn.Identity(), to_k=torch.nn.Identity(),
                           to_v=torch.nn.Identity(), to_out=[torch.nn.Identity(),torch.nn.Identity()],
                           to_out_prope=[torch.nn.Identity()])
    x = torch.randn(1, 3, 8)
    saved_x = x.clone()
    processor(attn, x, kv_cache=cache, is_cache=is_cache)
    assert torch.equal(x, saved_x)
    expected = torch.cat([x.unflatten(2, (2,4)).transpose(1,2)]*2, dim=-1) if is_cache else original_key
    assert torch.equal(cache['k'].data, expected)


def test_sage_dispatch_preserves_upstream_layout_and_noncausal_mask(monkeypatch):
    module = ModuleType('sageattention')
    module.sageattn = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, 'sageattention', module)
    q, k, v = object(), object(), object()
    assert attention(q, k, v, 'sageattn') is module.sageattn.return_value
    module.sageattn.assert_called_once_with(q, k, v, tensor_layout='HND', is_causal=False)


def test_backend_configuration_only_touches_self_attention():
    cls = type('CausalCameraPRopeWanAttnProcessor2_0', (), {})
    cross = object()
    model = SimpleNamespace(blocks=[SimpleNamespace(attn1=SimpleNamespace(processor=cls()),
                                                   attn2=SimpleNamespace(processor=cross))])
    assert configure(model, 'sdpa') == 1
    assert model.blocks[0].attn1.processor._tracer_backend == 'sdpa'
    assert model.blocks[0].attn2.processor is cross
    with pytest.raises(ValueError):
        configure(model, 'unknown')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='SageAttention requires CUDA')
@pytest.mark.parametrize('q_len,k_len', [(880, 4400), (3520, 17600)])
def test_sage_matches_direct_official_call_and_is_close_to_sdpa(q_len, k_len):
    from sageattention import sageattn
    torch.manual_seed(43)
    q = torch.randn(2, 4, q_len, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(2, 4, k_len, 128, device='cuda', dtype=torch.bfloat16)
    v = torch.randn_like(k)
    with torch.inference_mode():
        # SageAttention 1.0.6 smooths K in-place; compare identical fresh inputs.
        # The processor supplies fresh torch.cat storage, never live cached K.
        adapted_k, official_k = k.clone(), k.clone()
        actual = attention(q, adapted_k, v, 'sageattn')
        official = sageattn(q, official_k, v, tensor_layout='HND', is_causal=False)
        assert torch.equal(actual, official)
        assert torch.equal(adapted_k, official_k)
        reference = attention(q, k, v, 'sdpa')
        assert torch.isfinite(actual).all()
        error = (actual.float()-reference.float()).norm()/reference.float().norm()
        assert error < .04, error.item()
