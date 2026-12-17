"""CPU checks for W3/W4 GPTQ and TurboBoA loading; no CUDA or model assets."""
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn

from quant.activation import named_block_linears
from quant.checkpoint_compat import (
    HYWORLD_FORMAT, LINGBOT_FORMAT, TRACER_CHECKPOINT_FORMAT, TRACER_FACTORS_FORMAT,
)
from quant.integer_linear import IntegerLinear
from quant.integer_weights import convert_checkpoint, recover_weight, restore_weight
from quant.tracer import TracerLinear
from runners.checkpoint_contract import validate_inference_checkpoint


class LoadedIntegerLayers(Exception):
    """Stop the real runner after loading and before video generation."""


def tiny_model():
    model = nn.Module()
    block = nn.Module()
    block.self_attn = nn.ModuleDict({
        name: nn.Linear(64, 64, dtype=torch.bfloat16) for name in ('k', 'v')
    })
    model.blocks = nn.ModuleList([block])
    return model


def prepare_runner(tmp_path, monkeypatch, family, command, backend,
                   *, requested='turboboa', recorded='turboboa', adapter_method=None,
                   weight_bits=4, activation_bits=8):
    """Use actual parsers/loaders; replace only heavyweight model construction."""
    model = tiny_model()
    source_path, adapter_path = tmp_path / 'quant_model.pt', tmp_path / 'tracer.pt'
    argv = ['runner', command, '--quant-checkpoint', str(source_path),
            '--method', requested, '--weight-bit', str(weight_bits), '--act-bit', str(activation_bits),
            '--quant-backend', backend, '--output-dir', str(tmp_path / 'output')]
    source = dict(method=recorded, weight_bits=weight_bits, activation_bits=activation_bits,
                  activation_granularity='token',
                  integer_conversion={'source_sha256': 'a' * 64})
    if family == 'hyworld':
        import runners.hyworld_quant as runner
        source['format'] = HYWORLD_FORMAT
        argv += ['--model-id', str(tmp_path), '--ar-model-path', str(tmp_path),
                 '--checkpoint-path', str(tmp_path)]
        monkeypatch.setattr(runner, 'load_run_samples', lambda *a: [object()])
        runtime = SimpleNamespace(pipe=SimpleNamespace(transformer=model))
        monkeypatch.setattr(runner, 'build_runner', lambda *a: (runtime, None, tmp_path))
        monkeypatch.setattr(runner, 'destroy_process_group', lambda: None)
    elif family == 'lingbot':
        import runners.lingbot_v2_quant as runner
        source.update(format=LINGBOT_FORMAT,
                      model_variant='lingbot_v2', lingbot_model_size='14b')
        if activation_bits == 6:
            source.update(lingbot_model_size='1.3b', lingbot_num_heads=12)
            argv += ['--lingbot-model-size', '1.3b']
        argv += ['--model-variant', 'lingbot_v2', '--checkpoint-dir', str(tmp_path),
                 '--example-dir', str(tmp_path)]
        monkeypatch.setattr(runner, 'load_samples', lambda *a: [object()])
        monkeypatch.setattr(runner, 'initialize_from_torchrun', lambda: False)
        monkeypatch.setattr(runner, 'world_size', lambda: 1)
        runtime = SimpleNamespace(model=model)
        monkeypatch.setattr(runner, 'build_pipeline', lambda *a: (runtime, None, None, None))
    else:
        import runners.matrixgame2_quant as runner
        source.update(format=runner.BASE_FORMAT, cache_mode='full', sample_shift=5.0,
                      base_checkpoint_dir=str(tmp_path))
        argv += ['--checkpoint-dir', str(tmp_path)]
        monkeypatch.setattr(runner, 'load_samples', lambda *a: [object()])
        monkeypatch.setattr(runner, 'build_pipeline', lambda *a: SimpleNamespace(model=model))
        monkeypatch.setenv('WORLD_SIZE', '1')
    if command == 'infer_tracer':
        argv += ['--tracer-checkpoint', str(adapter_path)]
        if family != 'matrixgame2':
            argv += ['--tracer-only']
    monkeypatch.setattr(sys, 'argv', argv)

    # These committed BF16 weights are already on an exact W3/W4 grid. Conversion
    # must preserve them and their method metadata, without calibrating anything.
    weights = {}
    levels = 2 ** weight_bits
    for index, (name, layer) in enumerate(named_block_linears(model).items()):
        values = torch.arange(layer.weight.numel()).reshape(layer.weight.shape)
        weights[name] = (((values + index) % levels - levels // 2) * .03125).bfloat16()
    key = 'weights' if family == 'matrixgame2' else 'linears'
    source[key] = weights
    converted = convert_checkpoint(source)
    assert converted['method'] == recorded
    for name, entry in converted[key]['layers'].items():
        assert entry['kind'] == 'linear'
        assert entry['weight']['bits'] == weight_bits
        rows, width = entry['weight']['shape']
        assert entry['weight']['qweight'].shape == (rows, (width * weight_bits + 7) // 8)
        assert torch.equal(restore_weight(entry['weight']), weights[name])
    torch.save(converted, source_path)

    targets = tuple(weights)
    state = {name: {'A': torch.full((3, 64), .125, dtype=torch.bfloat16),
                    'B': torch.full((64, 3), .25, dtype=torch.bfloat16)}
             for name in targets}
    adapter = dict(format=TRACER_CHECKPOINT_FORMAT, model_family=family,
                   components=[], method=adapter_method or recorded,
                   source_quant_sha256='a' * 64, weight_bits=weight_bits, activation_bits=activation_bits,
                   activation_granularity='token',
                   tracer=dict(format=TRACER_FACTORS_FORMAT, targets=targets,
                               rank=3, alpha=6.0, state=state))
    if family == 'lingbot':
        adapter.update(model_variant='lingbot_v2', lingbot_model_size=source['lingbot_model_size'])
        if activation_bits == 6:
            adapter['lingbot_num_heads'] = 12
    elif family == 'matrixgame2':
        args = runner.parse_args(argv[1:])
        adapter.update(runner.tracer_identity(args, 'a' * 64))
        adapter['method'] = adapter_method or recorded
    torch.save(adapter, adapter_path)
    return runner, model, converted[key], state


@pytest.mark.parametrize('family,weight_bits,activation_bits', [
    (family, w, a) for family in ('hyworld', 'lingbot', 'matrixgame2')
    for w, a in ((3, 8), (4, 8), (4, 6)) if a != 6 or family != 'matrixgame2'
])
@pytest.mark.parametrize('command', ['infer', 'infer_tracer'])
@pytest.mark.parametrize('backend', ['integer', 'nunchaku-cuda', 'humming-cuda'])
@pytest.mark.parametrize('method', ['gptq', 'turboboa'])
def test_runners_install_integer_layers_and_preserve_corrections(
        tmp_path, monkeypatch, family, command, backend, method, weight_bits, activation_bits):
    runner, model, payload, state = prepare_runner(
        tmp_path, monkeypatch, family, command, backend,
        requested=method, recorded=method, weight_bits=weight_bits, activation_bits=activation_bits)
    import quant.integer_linear as integer
    from quant.humming_linear import HummingLinear
    install = integer.install_integer_linears
    biases = {name: layer.bias.detach().clone()
              for name, layer in named_block_linears(model).items()}

    def install_and_stop(target, entries, **kwargs):
        assert target is model
        assert install(target, entries, **kwargs) == 2
        for name, entry in payload['layers'].items():
            module = model.get_submodule(name)
            if command == 'infer_tracer':
                assert isinstance(module, TracerLinear)
                assert module.rank == 3 and module.scaling == 2.0
                for factor in ('A', 'B'):
                    assert torch.equal(getattr(module, factor), state[name][factor])
                module = module.base
            expected_type = HummingLinear if backend == 'humming-cuda' else IntegerLinear
            assert type(module) is expected_type
            assert module.bits == weight_bits and module.legacy
            assert module.activation_bits == activation_bits
            assert module.activation_group_size is None
            assert module._cast_activation_to_source == (family == 'matrixgame2')
            assert torch.equal(module.qweight, entry['weight']['qweight'])
            assert torch.equal(module.scales, entry['weight']['scales'])
            assert torch.equal(module.zeros, entry['weight']['zeros'])
            assert torch.equal(module.bias, biases[name])
        raise LoadedIntegerLayers

    monkeypatch.setattr(integer, 'install_integer_linears', install_and_stop)
    with pytest.raises(LoadedIntegerLayers):
        runner.main()


@pytest.mark.parametrize('family', ['hyworld', 'lingbot', 'matrixgame2'])
@pytest.mark.parametrize('command', ['infer', 'infer_tracer'])
@pytest.mark.parametrize('requested,recorded', [('turboboa', 'gptq'), ('gptq', 'turboboa')])
@pytest.mark.parametrize('weight_bits', [3, 4])
def test_cross_method_base_is_rejected_before_integer_installation(
        tmp_path, monkeypatch, family, command, requested, recorded, weight_bits):
    runner, model, _, _ = prepare_runner(
        tmp_path, monkeypatch, family, command, 'integer',
        requested=requested, recorded=recorded, weight_bits=weight_bits)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(ValueError, match='method'):
        runner.main()
    assert all(isinstance(layer, nn.Linear) for layer in model.blocks[0].self_attn.values())
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


@pytest.mark.parametrize('family', ['hyworld', 'lingbot', 'matrixgame2'])
@pytest.mark.parametrize('requested,adapter_method', [('turboboa', 'gptq'), ('gptq', 'turboboa')])
@pytest.mark.parametrize('weight_bits', [3, 4])
def test_cross_method_tracer_is_rejected_before_correction_installation(
        tmp_path, monkeypatch, family, requested, adapter_method, weight_bits):
    runner, model, _, _ = prepare_runner(
        tmp_path, monkeypatch, family, 'infer_tracer', 'integer',
        requested=requested, recorded=requested, adapter_method=adapter_method,
        weight_bits=weight_bits)
    with pytest.raises(ValueError, match='method'):
        runner.main()
    assert not any(isinstance(layer, (TracerLinear, IntegerLinear)) for layer in model.modules())


@pytest.mark.parametrize('family', ['hyworld', 'lingbot', 'matrixgame2'])
@pytest.mark.parametrize('command', ['infer', 'infer_tracer'])
@pytest.mark.parametrize('method', ['gptq', 'turboboa'])
@pytest.mark.parametrize('weight_bits', [3, 4])
@pytest.mark.parametrize('mismatch', ['requested_vs_checkpoint', 'checkpoint_vs_layer'])
def test_inconsistent_weight_bits_are_rejected_before_model_mutation(
        tmp_path, monkeypatch, family, command, method, weight_bits, mismatch):
    runner, model, _, _ = prepare_runner(
        tmp_path, monkeypatch, family, command, 'integer',
        requested=method, recorded=method, weight_bits=weight_bits)
    path = tmp_path / 'quant_model.pt'
    checkpoint = torch.load(path, weights_only=True)
    other_bits = 7 - weight_bits
    if mismatch == 'requested_vs_checkpoint':
        checkpoint['weight_bits'] = other_bits
        message = 'weight_bits'
    else:
        key = 'weights' if family == 'matrixgame2' else 'linears'
        entries = checkpoint[key]['layers']
        last = next(reversed(entries))
        # Keep the replacement weight internally valid, with its own correct
        # packed shape; only its bit width disagrees with the checkpoint.
        weight = torch.zeros(entries[last]['weight']['shape'], dtype=torch.bfloat16)
        entries[last]['weight'] = recover_weight(weight, other_bits)
        message = 'integer bit metadata mismatch'
    torch.save(checkpoint, path)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(ValueError, match=message):
        runner.main()
    assert all(isinstance(layer, nn.Linear) for layer in model.blocks[0].self_attn.values())
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


@pytest.mark.parametrize('family', ['hyworld', 'lingbot', 'matrixgame2'])
@pytest.mark.parametrize('method', ['gptq', 'turboboa'])
@pytest.mark.parametrize('weight_bits', [3, 4])
def test_tracer_bit_width_must_match_its_quantized_base(
        tmp_path, monkeypatch, family, method, weight_bits):
    runner, model, _, _ = prepare_runner(
        tmp_path, monkeypatch, family, 'infer_tracer', 'integer',
        requested=method, recorded=method, weight_bits=weight_bits)
    path = tmp_path / 'tracer.pt'
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['weight_bits'] = 7 - weight_bits
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='weight_bits differ'):
        runner.main()
    assert not any(isinstance(layer, (TracerLinear, IntegerLinear)) for layer in model.modules())


@pytest.mark.parametrize('recorded', [
    'turboboa', 'TurboBoA', 'turboboa-hyworld-causal-rope-prope',
    'turboboa-lingbot-causal-video',
])
@pytest.mark.parametrize('field', ['method', 'report'])
def test_legacy_turboboa_method_metadata_is_accepted(recorded, field):
    checkpoint = dict(weight_bits=4, activation_bits=8, activation_granularity='token')
    checkpoint[field] = recorded if field == 'method' else {'method': recorded}
    args = SimpleNamespace(method='turboboa', weight_bit=4, act_bit=8,
                           activation_granularity='token')
    validate_inference_checkpoint(checkpoint, args)


@pytest.mark.parametrize('change', [{'activation_bits': 7}, {'weight_bits': 3, 'activation_bits': 6},
                                    {'activation_granularity': 'tensor'}])
def test_turboboa_integer_loader_rejects_incompatible_activation_contract(change):
    from quant.integer_linear import validate_plain_checkpoint
    source = dict(method='turboboa', weight_bits=4, activation_bits=8,
                  activation_granularity='token',
                  linears={'blocks.0': torch.zeros(2, 4, dtype=torch.bfloat16)})
    checkpoint = convert_checkpoint(source)
    checkpoint.update(change)
    with pytest.raises(ValueError, match='token-quantized'):
        validate_plain_checkpoint(checkpoint)
