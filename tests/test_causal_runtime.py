import pytest
import torch
from quant.causal_runtime import cache_refresh_required, cache_indices, update_cache_indices


@pytest.mark.parametrize('window,sink', [(-1,0),(4,0),(5,1),(9,1),(12,4)])
def test_refresh_decision_matches_future_read_sets(window,sink):
    # Independent set oracle, including final chunk and overlapping sink/recent.
    total,chunk=40,4
    for start in range(0,total,chunk):
        end=start+chunk
        next_end=end+chunk if end<total else None
        if next_end is None:
            needed=set()
        elif window<0:
            needed=set(range(next_end))
        else:
            needed=set(range(min(sink,next_end))) | set(range(max(sink,next_end-(window-sink)),next_end))
        assert cache_refresh_required(start,end,next_end,window,sink)==bool(set(range(start,end)) & needed)


def test_host_metadata_never_reads_device_scalar(monkeypatch):
    c=dict(global_end_index=torch.zeros(1,dtype=torch.long),local_end_index=torch.zeros(1,dtype=torch.long),_host_indices=(0,0))
    def fail(*a,**kw): raise AssertionError('unexpected scalar read')
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor,'item',fail)
        for g,l in [(4,4),(4,4),(8,5),(8,5),(12,5)]:
            update_cache_indices(c,g,l)
            assert cache_indices(c)==(g,l)
    assert c['global_end_index'].item()==12 and c['local_end_index'].item()==5


def test_host_metadata_disabled_for_replaced_distributed_forward():
    # Exercise the actual initializer without allocating a model/GPU. A world
    # size of one alone does not prove that SP's alternate writer is absent.
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    source = Path('third_party/model_backends/experiments/LingBot-v2/wan/image2video.py').read_text()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WanI2VCausal')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_initialize_self_kv_cache')
    ns = dict(torch=torch, enabled=lambda name: True)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<initializer>', 'exec'), ns)
    for safe in (False, True):
        pipe = SimpleNamespace(use_chunked_kv=False, infer_mode='causal_fast', sp_size=1,
                               _cache_optimization_safe=safe)
        caches = ns[method.name](pipe, 1, [1, 5, 1, 2], torch.bfloat16, 'cpu')
        assert ('_host_indices' in caches[0]) == safe
