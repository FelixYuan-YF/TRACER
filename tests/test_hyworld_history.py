import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from runners.hyworld_history import (
    history_indices, history_source, install, predict_source, validate_args, validate_records, native_budget_source,
)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT/'upstream/HY-WorldPlay'
OFFICIAL = OFFICIAL if OFFICIAL.exists() else None


def method(root, relative, cls, name):
    tree = ast.parse((root/relative).read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return ast.unparse(next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name))


@pytest.mark.parametrize('current,expected', [(0,[]),(1,[0]),(4,[0,1,2,3]),(5,[0,1,2,3,4]),
                                            (8,[0,4,5,6,7]),(36,[0,32,33,34,35])])
def test_exact_history_no_future_or_duplicate_sink(current, expected):
    assert history_indices(current) == expected


@pytest.mark.parametrize('bundled', [False, True])
def test_actual_pipeline_changes_only_selection_trace_and_capacity(bundled):
    root = ROOT/'third_party/model_backends/experiments/HY-WorldPlay' if bundled else OFFICIAL
    if root is None:
        pytest.skip('Official checkout not available')
    source = method(root, 'wan/inference/pipeline_wan_w_mem_relative_rope.py', 'WanPipeline', '__call__')
    old = ast.parse(source).body[0]; old.decorator_list = []
    original_selection = next(n for n in ast.walk(old) if isinstance(n, ast.If)
        and len(n.body)==1 and isinstance(n.body[0],ast.Assign)
        and ast.unparse(n.body[0].value).startswith('select_mem_frames_wan('))
    new = ast.parse(history_source(source,bundled=bundled)).body[1]

    class Restore(ast.NodeTransformer):
        def visit_If(self,node):
            if ast.unparse(node) == 'if chunk_i == 0:\n    self._tracer_history_trace = []':
                return None
            if (ast.unparse(node.test)=='use_memory' and len(node.body)==1
                    and ast.unparse(node.body[0]).startswith('selected_frame_indices = self._tracer_select_history(')):
                return deepcopy(original_selection)
            return self.generic_visit(node)
        def visit_Call(self,node):
            if bundled and ast.unparse(node.func)=='self.init_kv_cache':
                assert ast.unparse(node.args[1]) == 'min(n_latent, 5)'
                node.args[1] = ast.Name(id='n_latent',ctx=ast.Load())
            return self.generic_visit(node)
    assert ast.dump(old) == ast.dump(Restore().visit(new))


def test_bundled_predict_changes_only_size_assertion():
    root = ROOT/'third_party/model_backends/experiments/HY-WorldPlay'
    source = method(root,'wan/generate.py','WanRunner','predict')
    old = ast.parse(source).body[0]
    new = ast.parse(predict_source(source)).body[1]
    before = next(n for n in ast.walk(old) if isinstance(n,ast.Assert))
    after = next(n for n in ast.walk(new) if isinstance(n,ast.Assert))
    assert ast.unparse(after.test) == 'memory_frames == 5 and temporal_context_size == 4 and (pred_latent_size == 4)'
    after.test,after.msg = deepcopy(before.test),deepcopy(before.msg)
    assert ast.dump(old)==ast.dump(new)


class FakePipe:
    def init_kv_cache(self, batch_size, max_frames, dtype, device):
        self.capacity = max_frames

    @torch.no_grad()
    def __call__(self, chunk_i):
        batch_size, n_latent, transformer_dtype, device = 1,40,None,None
        if chunk_i == 0:
            self.init_kv_cache(batch_size, n_latent, transformer_dtype, device)
        selected_frame_indices = None
        if chunk_i > 0:
            current_frame_idx = chunk_i*4
            use_memory = True
            if use_memory and current_frame_idx >= 5:
                selected_frame_indices = select_mem_frames_wan(current_frame_idx)
            elif use_memory:
                selected_frame_indices = list(range(0, current_frame_idx))
        return selected_frame_indices, torch.is_grad_enabled()


class FakeRunner:
    def predict(self,input_dict):
        memory_frames,temporal_context_size,pred_latent_size = input_dict
        assert memory_frames == temporal_context_size + pred_latent_size
        return self.pipe(0)


def test_runtime_trace_resets_and_no_grad_is_preserved():
    class Pipe(FakePipe): pass
    class Runner(FakeRunner): pass
    runner=Runner(); runner.pipe=Pipe()
    args=SimpleNamespace(hyworld_kv_policy='sink-recent',memory_frames=5,temporal_context_size=4,pred_latent_size=4)
    install(runner,args)
    assert runner.predict((5,4,4)) == (None,False)
    assert runner.pipe.capacity == 5
    assert runner.pipe(1) == ([0,1,2,3],False)
    assert runner.pipe(2) == ([0,4,5,6,7],False)
    assert len(runner.pipe._tracer_history_trace)==2
    runner.predict((5,4,4))
    assert runner.pipe._tracer_history_trace==[]


def test_opt_in_and_source_drift_guards():
    assert install(object(),SimpleNamespace()) is None
    args=SimpleNamespace(hyworld_kv_policy='sink-recent',memory_frames=5,temporal_context_size=4,pred_latent_size=4)
    validate_args(args,official=True)
    args.command='calibrate'
    with pytest.raises(ValueError,match='inference-only'):validate_args(args)
    args.command='bf16';args.memory_frames=16
    with pytest.raises(ValueError,match='5'):validate_args(args)
    with pytest.raises(ValueError,match='history source'):history_source('def f(): return 1',bundled=False)


def test_residency_audit_rejects_full_kv_even_when_report_claims_window():
    item=dict(shape=[1,24,5*390,256],dtype='torch.bfloat16')
    row=dict(history_trace=[dict(current_frame=i*4,selected_frames=history_indices(i*4)) for i in range(1,10)],
             residency=dict(kv_layers=[dict(k=deepcopy(item),v=deepcopy(item)) for _ in range(30)]))
    report=dict(configuration=dict(hyworld_kv_policy='sink-recent',height=480,width=832,num_chunks=10),records=[row])
    validate_records(report)
    row['residency']['kv_layers'][0]['k']['shape'][2]=16*390
    with pytest.raises(AssertionError):validate_records(report)


@pytest.mark.parametrize('bundled', [False, True])
def test_native_budget_preserves_all_numerical_operations(bundled):
    root = ROOT/'third_party/model_backends/experiments/HY-WorldPlay' if bundled else OFFICIAL
    if root is None:
        pytest.skip('Official checkout not available')
    source = method(root,'wan/inference/pipeline_wan_w_mem_relative_rope.py','WanPipeline','__call__')
    old = ast.parse(source).body[0]; old.decorator_list = []
    new = ast.parse(native_budget_source(source,bundled=bundled)).body[1]

    class Restore(ast.NodeTransformer):
        def visit_If(self,node):
            if ast.unparse(node).startswith(('if chunk_i == 0:\n    self._tracer_history_trace = []',
                                            'if selected_frame_indices is not None:\n    self._tracer_history_trace.append')):
                return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            if not bundled and ast.unparse(node.func) == 'select_mem_frames_wan':
                for kw in node.keywords:
                    if kw.arg in ('memory_frames','temporal_context_size','pred_latent_size'):
                        assert ast.unparse(kw.value) == f'self._tracer_native_budget[{kw.arg!r}]'
                        kw.value = ast.Constant({'memory_frames':16,'temporal_context_size':12,'pred_latent_size':4}[kw.arg])
            if bundled and ast.unparse(node.func) == 'self.init_kv_cache':
                assert ast.unparse(node.args[1]) == "min(n_latent, self._tracer_native_budget['memory_frames'])"
                node.args[1] = ast.Name(id='n_latent',ctx=ast.Load())
            return self.generic_visit(node)
    assert ast.dump(old) == ast.dump(Restore().visit(new))


def test_native_budget_audit_rejects_wrong_history_and_storage():
    args=SimpleNamespace(hyworld_kv_policy='native-budget',memory_frames=8,temporal_context_size=4,pred_latent_size=4)
    validate_args(args,official=True)
    args.command='calibrate'
    with pytest.raises(ValueError,match='inference-only'): validate_args(args)
    args.command='bf16';args.memory_frames=16
    with pytest.raises(ValueError,match='8/4/4'): validate_args(args,official=True)
    item=dict(shape=[1,24,8*390,256],dtype='torch.bfloat16')
    trace=[dict(current_frame=i,selected_frames=list(range(min(i,4)))+list(range(max(4,i-4),i))) for i in range(4,40,4)]
    row=dict(history_trace=trace,residency=dict(kv_layers=[dict(k=deepcopy(item),v=deepcopy(item)) for _ in range(30)]))
    report=dict(configuration=dict(hyworld_kv_policy='native-budget',height=480,width=832,num_chunks=10),records=[row])
    validate_records(report)
    row['residency']['kv_layers'][0]['k']['shape'][2]=16*390
    with pytest.raises(AssertionError): validate_records(report)
    row['residency']['kv_layers'][0]['k']['shape'][2]=8*390
    row['history_trace'][-1]['selected_frames'][-1]=36
    with pytest.raises(AssertionError): validate_records(report)
