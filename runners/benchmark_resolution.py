"""Opt-in spatial geometry adaptation for the 480x832 comparison only.

Defaults and vendored source files stay untouched. HYWorld retains upstream
operations; only its literal token counts and ProPE grid dimensions change.
The resulting BF16 path must be labeled as geometry-adapted upstream.
"""
import ast
import inspect
import linecache
import textwrap

def add_option(parser):
    parser.add_argument('--experimental-resolution', action='store_true', help='Enable the benchmark-only 480x832 geometry adapter; defaults stay native')

def resolution(args, family):
    native = {'hyworld': (704, 1280)}[family]
    size = (getattr(args, 'height', native[0]), getattr(args, 'width', native[1]))
    if size != native and (size != (480, 832) or not getattr(args, 'experimental_resolution', False)):
        raise ValueError(f'{family}: non-native resolution requires --experimental-resolution and --height 480 --width 832; HYWorld native indexing uses 880 tokens')
    if size != native and getattr(args, 'command', 'bf16') not in ('bf16', 'infer', 'infer_tracer'):
        raise ValueError('Experimental resolution is inference-only; existing calibration stays native')
    return size

def geometry_source(source, *, tokens=None, grid=None, expected_tokens=0):
    """Rewrite only audited literals, rejecting upstream drift instead of guessing."""
    tree = ast.parse(textwrap.dedent(source))
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    function.decorator_list = []
    token_nodes = [n for n in ast.walk(function) if isinstance(n, ast.Constant) and type(n.value) is int and (n.value == 880)]
    if len(token_nodes) != expected_tokens:
        raise ValueError(f'Unexpected HYWorld geometry: {len(token_nodes)} token literals, expected {expected_tokens}')
    for node in token_nodes:
        node.value = tokens
    if grid is not None:
        calls = [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and (n.func.id == 'prope_qkv')]
        if len(calls) != 1:
            raise ValueError('Expected one HYWorld ProPE call')
        kw = {k.arg: k.value for k in calls[0].keywords}
        for (name, original, value) in [('patches_x', 40, grid[1]), ('patches_y', 22, grid[0])]:
            if not isinstance(kw.get(name), ast.Constant) or kw[name].value != original:
                raise ValueError(f'Unexpected upstream {name}')
            kw[name].value = value
    return 'from __future__ import annotations\n' + ast.unparse(tree) + '\n'

def _adapt_function(function, **kwargs):
    original = inspect.unwrap(function)
    if original.__code__.co_freevars:
        raise ValueError('Cannot adapt a closure')
    source = geometry_source(inspect.getsource(original), **kwargs)
    filename = original.__code__.co_filename + '.tracer-480x832-' + original.__name__
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(original.__globals__)
    exec(compile(source, filename, 'exec'), namespace)
    return namespace[original.__name__]

def install_hyworld(pipe, args, *, official=False):
    (height, width) = resolution(args, 'hyworld')
    if (height, width) == (704, 1280):
        return None
    import torch
    grid = (height // 32, width // 32)
    tokens = grid[0] * grid[1]
    cls = type(pipe)
    processor_classes = {type(b.attn1.processor) for b in pipe.transformer.blocks}
    if len(processor_classes) != 1:
        raise ValueError('Expected a single HYWorld camera processor class')
    processor = processor_classes.pop()
    if not getattr(cls, '_tracer_resolution_adapted', False):
        call = _adapt_function(cls.__call__, tokens=tokens, expected_tokens=4 if official else 6)
        attention = _adapt_function(processor.__call__, grid=grid)
        init = None if official else _adapt_function(cls.init_kv_cache, tokens=tokens, expected_tokens=1)
        cls.__call__ = torch.no_grad()(call)
        processor.__call__ = attention
        if init is not None:
            cls.init_kv_cache = init
        cls._tracer_resolution_adapted = True
    metadata = dict(kind='spatial-geometry-only', height=height, width=width, tokens_per_frame=tokens, prope_grid=list(grid), official_operations=official)
    pipe._tracer_resolution = metadata
    return metadata
