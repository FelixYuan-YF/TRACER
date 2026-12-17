"""Opt-in history budgets; retain upstream numerical operations and defaults."""
import ast
import inspect
import linecache
import textwrap

def add_option(parser):
    parser.add_argument('--hyworld-kv-policy', choices=('native', 'sink-recent', 'native-budget'), default='native', help='sink-recent requires 5/4/4; native-budget uses native pose selection with 8/4/4 sizes')

def validate_args(args, *, official=False):
    sizes = (args.memory_frames, args.temporal_context_size, args.pred_latent_size)
    if getattr(args, 'hyworld_kv_policy', 'native') == 'sink-recent':
        if sizes != (5, 4, 4):
            raise ValueError('sink-recent requires memory_frames=5, temporal_context_size=4, pred_latent_size=4')
        if getattr(args, 'command', 'bf16') not in ('bf16', 'infer', 'infer_tracer'):
            raise ValueError('sink-recent is inference-only; do not change existing adapter calibration')
    elif getattr(args, 'hyworld_kv_policy', 'native') == 'native-budget':
        if sizes != (8, 4, 4):
            raise ValueError('native-budget requires 8/4/4 for two completed history chunks')
        if getattr(args, 'command', 'bf16') not in ('bf16', 'infer', 'infer_tracer'):
            raise ValueError('native-budget is inference-only')
    elif official and sizes != (16, 12, 4):
        raise ValueError('Official HYWorld requires 16/12/4; upstream hardcodes its native memory policy')
    elif sizes[0] != sizes[1] + sizes[2]:
        raise ValueError('memory_frames must equal temporal_context_size + pred_latent_size')

def history_indices(current_frame):
    """Only completed history, no duplicate sink or current/future latent frames."""
    if current_frame < 0:
        raise ValueError('Negative frame index')
    return [] if current_frame == 0 else [0, *range(max(1, current_frame - 4), current_frame)]

def select_history(pipe, current_frame):
    frames = history_indices(current_frame)
    pipe._tracer_history_trace.append(dict(current_frame=current_frame, selected_frames=frames))
    return frames

def history_source(source, *, bundled):
    tree = ast.parse(textwrap.dedent(source))
    tree.body[0].decorator_list = []
    counts = dict(selection=0, reset=0, capacity=0)

    class Adapt(ast.NodeTransformer):

        def visit_If(self, node):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Assign) and isinstance(node.body[0].value, ast.Call) and isinstance(node.body[0].value.func, ast.Name) and (node.body[0].value.func.id == 'select_mem_frames_wan'):
                assert ast.unparse(node.body[0].targets[0]) == 'selected_frame_indices'
                assert len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
                assert ast.unparse(node.orelse[0].test) == 'use_memory'
                assert ast.unparse(node.orelse[0].body[0]) == 'selected_frame_indices = list(range(0, current_frame_idx))'
                counts['selection'] += 1
                return ast.parse('if use_memory:\n selected_frame_indices = self._tracer_select_history(current_frame_idx)').body[0]
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if ast.unparse(node) == 'selected_frame_indices = None':
                counts['reset'] += 1
                return [ast.parse('if chunk_i == 0:\n self._tracer_history_trace = []').body[0], node]
            return self.generic_visit(node)

        def visit_Call(self, node):
            if bundled and isinstance(node.func, ast.Attribute) and (ast.unparse(node.func) == 'self.init_kv_cache'):
                assert [ast.unparse(a) for a in node.args] == ['batch_size', 'n_latent', 'transformer_dtype', 'device']
                counts['capacity'] += 1
                node.args[1] = ast.parse('min(n_latent, 5)', mode='eval').body
            return self.generic_visit(node)
    tree = Adapt().visit(tree)
    if counts != dict(selection=1, reset=1, capacity=int(bundled)):
        raise ValueError(f'Unexpected HYWorld history source: {counts}')
    return 'from __future__ import annotations\n' + ast.unparse(ast.fix_missing_locations(tree)) + '\n'

def predict_source(source):
    """Adapt only the bundled runner's native-size assertion, not its computation."""
    tree = ast.parse(textwrap.dedent(source))
    tree.body[0].decorator_list = []
    assertions = [n for n in ast.walk(tree) if isinstance(n, ast.Assert) and ast.unparse(n.test) == 'memory_frames == temporal_context_size + pred_latent_size']
    if len(assertions) != 1:
        raise ValueError('Expected exactly one native HYWorld cache-size assertion')
    assertions[0].test = ast.parse('memory_frames == 5 and temporal_context_size == 4 and pred_latent_size == 4', mode='eval').body
    assertions[0].msg = ast.Constant('sink-recent requires 5 history frames, 4 recent frames and 4 frames per chunk')
    return 'from __future__ import annotations\n' + ast.unparse(ast.fix_missing_locations(tree)) + '\n'

def adapt_function(function, transform, **kwargs):
    original = inspect.unwrap(function)
    if original.__code__.co_freevars:
        raise ValueError('Cannot adapt a closure')
    source = transform(inspect.getsource(original), **kwargs)
    filename = original.__code__.co_filename + '.tracer-sink-recent-' + original.__name__
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(original.__globals__)
    exec(compile(source, filename, 'exec'), namespace)
    return namespace[original.__name__]

def native_budget_source(source, *, bundled):
    """Only parameterize upstream selection, cap storage and record selected frames."""
    tree = ast.parse(textwrap.dedent(source))
    tree.body[0].decorator_list = []
    counts = dict(selection=0, capacity=0, reset=0, trace=0)

    class Adapt(ast.NodeTransformer):

        def visit_Call(self, node):
            if ast.unparse(node.func) == 'select_mem_frames_wan':
                counts['selection'] += 1
                if not bundled:
                    values = {'memory_frames': 16, 'temporal_context_size': 12, 'pred_latent_size': 4}
                    found = set()
                    for kw in node.keywords:
                        if kw.arg in values:
                            assert isinstance(kw.value, ast.Constant) and kw.value.value == values[kw.arg]
                            kw.value = ast.parse(f'self._tracer_native_budget[{kw.arg!r}]', mode='eval').body
                            found.add(kw.arg)
                    assert found == set(values)
            if bundled and ast.unparse(node.func) == 'self.init_kv_cache':
                assert [ast.unparse(a) for a in node.args] == ['batch_size', 'n_latent', 'transformer_dtype', 'device']
                counts['capacity'] += 1
                node.args[1] = ast.parse("min(n_latent, self._tracer_native_budget['memory_frames'])", mode='eval').body
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if ast.unparse(node) == 'selected_frame_indices = None':
                counts['reset'] += 1
                return [ast.parse('if chunk_i == 0:\n self._tracer_history_trace = []').body[0], node]
            return self.generic_visit(node)

        def visit_With(self, node):
            if any((ast.unparse(i.context_expr) == 'self.progress_bar(total=4)' for i in node.items)):
                counts['trace'] += 1
                trace = ast.parse('if selected_frame_indices is not None:\n self._tracer_history_trace.append(dict(current_frame=current_frame_idx, selected_frames=list(selected_frame_indices)))').body[0]
                return [trace, self.generic_visit(node)]
            return self.generic_visit(node)
    tree = Adapt().visit(tree)
    if counts != dict(selection=1, capacity=int(bundled), reset=1, trace=1):
        raise ValueError(f'Unexpected HYWorld native-budget source: {counts}')
    return 'from __future__ import annotations\n' + ast.unparse(ast.fix_missing_locations(tree)) + '\n'

def install(runner, args, *, official=False):
    if getattr(args, 'hyworld_kv_policy', 'native') == 'native':
        return None
    validate_args(args, official=official)
    import torch
    pipe = runner.pipe
    cls = type(pipe)
    if args.hyworld_kv_policy == 'native-budget':
        if getattr(cls, '_tracer_history_adapted', False):
            raise ValueError('Cannot mix history policies in one process')
        if not getattr(cls, '_tracer_native_budget_adapted', False):
            call = adapt_function(cls.__call__, native_budget_source, bundled=not official)
            cls.__call__ = torch.no_grad()(call)
            cls._tracer_native_budget_adapted = True
        pipe._tracer_native_budget = dict(memory_frames=8, temporal_context_size=4, pred_latent_size=4)
        metadata = dict(policy='native-budget', max_history_latent_frames=8, generated_latent_frames_per_chunk=4, recent_latent_frames=4, pose_selected_latent_frames=4, kv_compression=False, official_operations=official)
        pipe._tracer_history_policy = metadata
        pipe._tracer_history_trace = []
        return metadata
    if getattr(cls, '_tracer_native_budget_adapted', False):
        raise ValueError('Cannot mix history policies in one process')
    if not getattr(cls, '_tracer_history_adapted', False):
        call = adapt_function(cls.__call__, history_source, bundled=not official)
        predict = None if official else adapt_function(type(runner).predict, predict_source)
        cls.__call__ = torch.no_grad()(call)
        cls._tracer_select_history = select_history
        if predict is not None:
            type(runner).predict = predict
        cls._tracer_history_adapted = True
    metadata = dict(policy='sink-recent', sink_latent_frames=1, recent_latent_frames=4, max_history_latent_frames=5, generated_latent_frames_per_chunk=4, kv_compression=False, official_operations=official)
    pipe._tracer_history_policy = metadata
    pipe._tracer_history_trace = []
    return metadata

def validate_records(report):
    """Audit selected indices and actual resident K/V tensors after each complete video."""
    policy = report['configuration'].get('hyworld_kv_policy', 'native')
    if policy not in ('sink-recent', 'native-budget'):
        return
    config = report['configuration']
    tokens = config['height'] // 32 * (config['width'] // 32)
    expected_trace = [dict(current_frame=i * 4, selected_frames=history_indices(i * 4)) for i in range(1, config['num_chunks'])]
    for record in report['records']:
        if policy == 'sink-recent':
            assert record['history_trace'] == expected_trace
        else:
            trace = record['history_trace']
            assert [r['current_frame'] for r in trace] == list(range(4, config['num_chunks'] * 4, 4))
            for row in trace:
                (current, frames) = (row['current_frame'], row['selected_frames'])
                assert len(frames) == min(current, 8) and frames == sorted(set(frames))
                assert all((0 <= f < current for f in frames))
                assert set(range(current - 4, current)).issubset(frames)
                if current >= 8:
                    old = frames[:-4]
                    assert old[0] % 4 == 0 and old == list(range(old[0], old[0] + 4))
        layers = record['residency']['kv_layers']
        assert len(layers) == 30
        expected_frames = len(record['history_trace'][-1]['selected_frames'])
        for layer in layers:
            for name in ('k', 'v'):
                item = layer[name]
                assert item['dtype'] == 'torch.bfloat16'
                if 'shape' in item:
                    assert item['shape'][2] == expected_frames * tokens
                else:
                    assert item['capacity_frames'] == (5 if policy == 'sink-recent' else 8) and item['resident_frames'] == expected_frames
                    assert item['end_index'] == expected_frames * tokens
