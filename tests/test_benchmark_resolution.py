import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from runners.benchmark_resolution import geometry_source, install_hyworld, resolution

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT/'third_party/model_backends/experiments/HY-WorldPlay'
OFFICIAL = ROOT/'upstream/HY-WorldPlay'
OFFICIAL = OFFICIAL if OFFICIAL.exists() else Path('/nonexistent')


def method_source(root, relative, cls, method):
    tree = ast.parse((root/relative).read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return ast.unparse(node)


@pytest.mark.parametrize('official', [False, True])
def test_actual_pipeline_changes_only_spatial_constants(official):
    root = OFFICIAL if official else BUNDLED
    if not root.exists():
        pytest.skip('Pinned official checkout unavailable')
    source = method_source(root, 'wan/inference/pipeline_wan_w_mem_relative_rope.py', 'WanPipeline', '__call__')
    adapted = geometry_source(source, tokens=390, expected_tokens=4 if official else 6)
    old = ast.parse(source).body[0]; old.decorator_list = []
    new = ast.parse(adapted).body[1]
    for node in ast.walk(new):
        if isinstance(node, ast.Constant) and node.value == 390:
            node.value = 880
    assert ast.dump(old) == ast.dump(new)
    processor = method_source(root, 'wan/models/dits/arwan_w_action_w_mem_relative_rope.py',
                              'CausalCameraPRopeWanAttnProcessor2_0', '__call__')
    old = ast.parse(processor).body[0]
    new = ast.parse(geometry_source(processor, grid=(15,26))).body[1]
    call = next(n for n in ast.walk(new) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'prope_qkv')
    kw = {k.arg:k.value for k in call.keywords}
    assert (kw['patches_x'].value, kw['patches_y'].value) == (26,15)
    kw['patches_x'].value,kw['patches_y'].value = 40,22
    assert ast.dump(old) == ast.dump(new)


def test_default_is_noop_and_non_native_requires_explicit_flag():
    args = SimpleNamespace(height=704,width=1280)
    assert install_hyworld(object(),args) is None
    args.height,args.width = 480,832
    with pytest.raises(ValueError,match='experimental-resolution'):
        resolution(args,'hyworld')
    args.experimental_resolution = True
    assert resolution(args,'hyworld') == (480,832)
    args.width = 800
    with pytest.raises(ValueError):
        resolution(args,'hyworld')


def test_upstream_drift_is_rejected():
    with pytest.raises(ValueError,match='token literals'):
        geometry_source('def f(): return 881',tokens=390,expected_tokens=1)






def prope_qkv(*,patches_x,patches_y):
    return patches_x,patches_y


class Processor:
    def __call__(self):
        return prope_qkv(patches_x=40,patches_y=22)


class Pipe:
    @torch.no_grad()
    def __call__(self):
        return 880, 880, 880, 880, torch.is_grad_enabled()


def test_runtime_adapter_preserves_no_grad_and_prope_grid():
    # Classes are per test to keep the process-local override isolated.
    class TestPipe(Pipe):
        pass
    class TestProcessor(Processor):
        pass
    pipe=TestPipe()
    pipe.transformer=SimpleNamespace(blocks=[SimpleNamespace(attn1=SimpleNamespace(processor=TestProcessor()))])
    args=SimpleNamespace(height=480,width=832,experimental_resolution=True)
    metadata=install_hyworld(pipe,args,official=True)
    assert pipe() == (390,390,390,390,False)
    assert pipe.transformer.blocks[0].attn1.processor() == (26,15)
    assert metadata['tokens_per_frame'] == 390
    assert install_hyworld(pipe,args,official=True) == metadata
    assert Pipe()()[:4] == (880,880,880,880)
