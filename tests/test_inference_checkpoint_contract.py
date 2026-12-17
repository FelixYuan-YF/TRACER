"""Prevent mislabeled inference runs while accepting existing checkpoint metadata."""
import hashlib
import pickle
import sys
from types import SimpleNamespace

import pytest
import torch

from quant.checkpoint_compat import HYWORLD_FORMAT, LINGBOT_FORMAT
from runners.checkpoint_contract import validate_tracer_source, validate_inference_checkpoint


def settings(**updates):
    values = dict(weight_bit=4, act_bit=8, activation_granularity='token', method='gptq')
    values.update(updates)
    return SimpleNamespace(**values)


def checkpoint(**updates):
    payload = dict(method='gptq', weight_bits=4, activation_bits=8,
                   activation_granularity='token', model_variant='lingbot_v2', linears={})
    payload.update(updates)
    return payload


@pytest.mark.parametrize('family', ['hyworld', 'lingbot'])
@pytest.mark.parametrize('command', ['infer', 'infer_tracer'])
@pytest.mark.parametrize('change,match', [
    ({'weight_bits': 3}, 'weight_bits'),
    ({'activation_bits': 6}, 'activation_bits'),
    ({'method': 'turboboa'}, 'method'),
    ({'activation_granularity': 'tensor'}, 'granularity'),
])
def test_runners_reject_mislabeled_checkpoint_before_weight_install(
        tmp_path, monkeypatch, family, command, change, match):
    if family == 'hyworld':
        import runners.hyworld_quant as runner
        monkeypatch.setattr(runner, 'load_run_samples', lambda *a: [object()])
        model = SimpleNamespace(pipe=SimpleNamespace(transformer=torch.nn.Linear(1, 1)))
        monkeypatch.setattr(runner, 'build_runner', lambda *a: (model, None, tmp_path))
        monkeypatch.setattr(runner, 'destroy_process_group', lambda: None)
        extra = ['--model-id', str(tmp_path), '--ar-model-path', str(tmp_path),
                 '--checkpoint-path', str(tmp_path)]
        payload = checkpoint(format=HYWORLD_FORMAT, **change)
    else:
        import runners.lingbot_v2_quant as runner
        monkeypatch.setattr(runner, 'load_samples', lambda *a: [object()])
        monkeypatch.setattr(runner, 'initialize_from_torchrun', lambda: False)
        monkeypatch.setattr(runner, 'world_size', lambda: 1)
        model = SimpleNamespace(model=torch.nn.Linear(1, 1))
        monkeypatch.setattr(runner, 'build_pipeline', lambda *a: (model, None, None, None))
        extra = ['--model-variant', 'lingbot_v2', '--checkpoint-dir', str(tmp_path),
                 '--example-dir', str(tmp_path)]
        payload = checkpoint(format=LINGBOT_FORMAT, **change)
    source = tmp_path / 'quant_model.pt'
    torch.save(payload, source)
    argv = ['runner', command, '--quant-checkpoint', str(source), '--method', 'gptq',
            '--weight-bit', '4', '--act-bit', '8', '--output-dir', str(tmp_path / 'output'), *extra]
    if command == 'infer_tracer':
        argv.append('--tracer-only')
    monkeypatch.setattr(sys, 'argv', argv)

    def must_not_install(*args, **kwargs):
        pytest.fail('Mismatched checkpoint reached model weight installation')
    monkeypatch.setattr(runner, 'load_quantized_linears', must_not_install)
    with pytest.raises(ValueError, match=match):
        runner.main()


@pytest.mark.parametrize('method', ['gptq', 'GPTQ', 'gptq-hyworld-standard', 'gptq-lingbot-standard'])
def test_existing_method_spellings(method):
    validate_inference_checkpoint(checkpoint(method=method), settings())


def test_legacy_report_method_and_a16_are_supported():
    payload = checkpoint(activation_bits=None, report={'method': 'gptq-hyworld-standard'})
    del payload['method']
    args = settings()
    args.act_bit = 16
    validate_inference_checkpoint(payload, args)


def test_missing_method_is_explicitly_unverified_not_invented():
    payload = checkpoint()
    del payload['method']
    with pytest.warns(RuntimeWarning, match='method cannot be verified'):
        validate_inference_checkpoint(payload, settings())


def test_report_method_mismatch_is_rejected():
    payload = checkpoint(report={'method': 'turboboa-hyworld-causal-rope-prope'})
    del payload['method']
    with pytest.raises(ValueError, match='method'):
        validate_inference_checkpoint(payload, settings())


def test_legacy_adapter_paths_are_portable_and_identity_is_unverified():
    payload = {'source_quant_checkpoint': '/old/checkpoints/quant_model.pt'}
    source = {'integer_conversion': {'source': '/other/location/quant_model.pt', 'source_sha256': 'a' * 64}}
    with pytest.warns(RuntimeWarning, match='base checkpoint identity cannot be verified'):
        validate_tracer_source(payload, source, source_path='/relocated/quant_model.pt', method='gptq')


def test_recorded_adapter_method_mismatch_is_rejected():
    with pytest.raises(ValueError, match='adapter method'):
        validate_tracer_source({'method': 'turboboa'}, {}, source_path='unused.pt', method='gptq')


def test_integer_adapter_digest_checks_original_checkpoint_without_old_path():
    source = {'integer_conversion': {'source': '/unavailable/old.pt', 'source_sha256': 'a' * 64}}
    validate_tracer_source({'source_quant_sha256': 'a' * 64}, source, source_path='unused.pt', method='gptq')
    with pytest.raises(ValueError, match='identity'):
        validate_tracer_source({'source_quant_sha256': 'b' * 64}, source, source_path='unused.pt', method='gptq')


def test_w4a6_adapter_report_identifies_the_original_quantized_base():
    source = {'integer_conversion': {'source_sha256': 'a' * 64}}
    adapter = {'report': {'base_checkpoint_sha256': 'a' * 64}}
    validate_tracer_source(adapter, source, source_path='unused.pt', method='gptq')
    adapter['report']['base_checkpoint_sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='identity'):
        validate_tracer_source(adapter, source, source_path='unused.pt', method='gptq')


def test_reference_adapter_digest_checks_actual_checkpoint(tmp_path):
    source_path = tmp_path / 'original.pt'
    source_path.write_bytes(b'original quantized checkpoint')
    payload = {'source_quant_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest()}
    validate_tracer_source(payload, {}, source_path=source_path, method='gptq')
    source_path.write_bytes(b'different checkpoint')
    with pytest.raises(ValueError, match='identity'):
        validate_tracer_source(payload, {}, source_path=source_path, method='gptq')


def test_missing_conversion_digest_is_explicitly_unverified():
    with pytest.warns(RuntimeWarning, match='lacks its original source_sha256'):
        validate_tracer_source({'source_quant_sha256': 'a' * 64}, {'integer_conversion': {}},
                                source_path='unused.pt', method='gptq')


def test_hy_checkpoint_loads_tensor_and_plain_metadata(tmp_path):
    from runners.hyworld_quant import load_hy_quant_checkpoint
    path = tmp_path/'quant_model.pt'
    payload = checkpoint(format=HYWORLD_FORMAT,
                         linears={'k': {'weight': torch.ones(2, 3)}})
    torch.save(payload, path)
    resolved, loaded = load_hy_quant_checkpoint(str(path))
    assert resolved == path.resolve()
    validate_inference_checkpoint(loaded, settings())
    torch.testing.assert_close(loaded['linears']['k']['weight'], payload['linears']['k']['weight'])


class CustomCheckpointObject:
    pass


def test_hy_downloaded_checkpoint_does_not_unpickle_custom_objects(tmp_path):
    from runners.hyworld_quant import load_hy_quant_checkpoint
    path = tmp_path/'quant_model.pt'
    torch.save({'format': HYWORLD_FORMAT,
                'extra': CustomCheckpointObject()}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_hy_quant_checkpoint(str(path))
