"""Public entrypoint contracts, without GPU/model downloads."""
import copy
import json
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchmark


MODELS = ['HYWorld', 'MatrixGame2', 'LingBotV2_1_3B', 'LingBotV2_14B']
PRECISIONS = [(model, bits, 8) for model in MODELS for bits in (3, 4)] + [
    ('HYWorld', 4, 6), ('LingBotV2_1_3B', 4, 6)]


def cli(tmp_path, model='HYWorld', *extra):
    return ['--model', model, '--data-root', str(tmp_path/'data'),
            '--example-dir', str(tmp_path/'example'), '--output', str(tmp_path/'output'), *extra]


def flag(argv, name):
    return argv[argv.index(name)+1]


@pytest.mark.parametrize('model,bits,act', PRECISIONS)
@pytest.mark.parametrize('method,label', [('gptq','GPTQ'), ('turboboa','TurboBoA')])
def test_downloaded_checkpoint_paths_match_public_inference_config(tmp_path, model, method, label, bits, act):
    flags = ['--method', method, '--weight-bits', str(bits), '--activation-bits', str(act)]
    args = benchmark.parse_args(cli(tmp_path, model, *flags))
    preview = subprocess.run(
        [str(benchmark.ROOT/'download_checkpoints.sh'), '--model', model, *flags, '--variant', 'tracer',
         '--data-root', str(args.data_root), '--repo', 'example/tracer-release', '--dry-run'],
        check=True, text=True, capture_output=True,
    )
    downloaded = set()
    for line in preview.stdout.splitlines():
        command = shlex.split(line.removeprefix('[dry-run] '))
        if command[:3] == ['hf', 'download', 'example/tracer-release']:
            downloaded.add(Path(flag(command, '--local-dir'))/command[3])
    argv = benchmark.worker_arguments(args, 'tracer')
    if model.startswith('LingBot'):
        expected = {Path(flag(argv, '--quant-root'))/f'W{bits}A{act}_{label}/quant_model.pt',
                    Path(flag(argv, '--tracer-root'))/f'W{bits}A{act}_{label}/tracer.pt'}
        suffix = 'A6' if act == 6 else ''
        assert flag(argv, '--worker') == f'{label}-W{bits}{suffix}+TRACER'
    else:
        expected = {Path(flag(argv, '--quant-checkpoint')), Path(flag(argv, '--tracer-checkpoint'))}
        assert 'infer_tracer' in argv
    directory = args.data_root/model/f'W{bits}A{act}_{label}'
    assert downloaded == expected == {directory/'quant_model.pt', directory/'tracer.pt'}
    assert not args.data_root.exists()


def successful_report(args, seconds=10.0):
    return dict(status='ok', protocol={}, measurement_complete=True, output_finite=True,
                records=[dict(phase=phase, output_shape=benchmark.expected_shape(args.model)) for phase, count in
                         [('warmup', args.warmup), ('measured', args.repeats)] for _ in range(count)],
                summary=dict(repeats=args.repeats, median_seconds=seconds,
                             peak_allocated_bytes=2**30, output_shape=benchmark.expected_shape(args.model)))


def write_reports(args, variant, report):
    paths = benchmark.report_paths(args, variant)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report))
    return paths


@pytest.mark.parametrize('model,bits,act', PRECISIONS)
@pytest.mark.parametrize('method', ['gptq', 'turboboa'])
def test_dry_run_lists_every_variant_without_output(tmp_path, capsys, model, method, bits, act):
    extra = ['--activation-bits','6'] if act == 6 else []
    benchmark.main(cli(tmp_path, model, '--method', method, '--weight-bits', str(bits), *extra, '--dry-run'))
    plan = json.loads(capsys.readouterr().out)
    assert not (tmp_path/'output').exists()
    assert (plan['warmup'], plan['repeats'], plan['seed']) == (5, 5, 42)
    assert plan['method'] == method
    assert (plan['weight_bits'], plan['activation_bits']) == (bits, act)
    assert [item['variant'] for item in plan['commands']] == ['bf16', 'quant', 'tracer']
    for item in plan['commands']:
        argv = item['argv']
        assert flag(argv, '--warmup') == flag(argv, '--repeats') == '5'
        assert flag(argv, '--seed') == '42'
        assert not any('{' in value or '}' in value for value in argv)
        if model.startswith('LingBot'):
            assert flag(argv, '--frame-num') == '77'
            assert flag(argv, '--local-attn-size') == '-1'
        elif model == 'HYWorld':
            assert flag(argv, '--num-chunks') == '5'
            assert flag(argv, '--hyworld-kv-policy') == 'native'
        else:
            assert flag(argv, '--duration') == '5'
            assert flag(argv, '--local-attn-size') == '-1'


@pytest.mark.parametrize('bits', [3,4])
def test_cp4_commands_preserve_physical_rank_mapping_and_overrides(tmp_path, capsys, bits):
    benchmark.main(cli(tmp_path, 'LingBotV2_14B', '--dry-run', '--topology', 'cp4',
                       '--gpus', '4,5,6,7', '--variant=tracer', '--warmup', '2', '--repeats', '3', '--seed', '7',
                       '--weight-bits', str(bits)))
    plan = json.loads(capsys.readouterr().out)
    assert len(plan['commands']) == 4
    for rank, item in enumerate(plan['commands']):
        argv = item['argv']
        assert flag(argv, '--gpu') == str(rank+4)
        assert flag(argv, '--bits') == str(bits)
        assert flag(argv, '--worker') == f'GPTQ-W{bits}+TRACER'
        assert flag(argv, '--output').endswith(f'/tracer/rank{rank}')
        assert (flag(argv, '--warmup'), flag(argv, '--repeats'), flag(argv, '--seed')) == ('2', '3', '7')


@pytest.mark.parametrize('extra', [
    ['--gpus', ''], ['--gpus', '-1'], ['--gpus', '0,0', '--topology', 'async-vae'],
    ['--gpus', '0,1'], ['--warmup', '-1'], ['--repeats', '0'], ['--seed', '-1'],
    ['--gpu-t5'], ['--topology', 'cp4', '--gpus', '0,1,2,3'],
    ['--base-checkpoint-alias', 'old/path'], ['--method', 'turboboa', '--variant', 'gptq'],
    ['--weight-bits', '2'], ['--weight-bits', '8'], ['--weight-bits', 'W3A8'], ['--weight-bits'],
])
def test_invalid_protocol_rejected_before_work(tmp_path, extra):
    with pytest.raises(SystemExit):
        benchmark.main(cli(tmp_path, 'HYWorld', '--dry-run', *extra))
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('model,bits', [('HYWorld',3), ('LingBotV2_1_3B',3), ('LingBotV2_14B',4), ('MatrixGame2',4)])
def test_unsupported_a6_rejected_before_work(tmp_path, model, bits):
    with pytest.raises(SystemExit):
        benchmark.main(cli(tmp_path, model, '--weight-bits', str(bits), '--activation-bits', '6', '--dry-run'))
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('flags', [
    ['--activation-bits','6','--bits','3','4'],
    ['--activation-bits','6','--model','lingbot_v2'],
    ['--activation-bits','6','--worker','GPTQ-W4'],
    ['--activation-bits','8','--worker','GPTQ-W4A6'],
])
def test_lingbot_rejects_unsupported_or_mislabeled_worker(tmp_path, flags):
    from tools.benchmark_end_to_end import parser, resolve_model_args
    args = parser().parse_args(['--output', str(tmp_path), *flags])
    with pytest.raises(ValueError):
        resolve_model_args(args)


@pytest.mark.parametrize('model', ['HYWorld', 'LingBotV2_1_3B'])
def test_a6_worker_and_reports_are_isolated_from_a8(tmp_path, monkeypatch, model):
    output = tmp_path/'output'
    output.mkdir()
    (output/'results.json').write_text('existing A8 results')
    root = output/'W4A6'
    def launch(command, **kwargs):
        worker = benchmark.parse_args(command[2:])
        assert worker.output == root
        write_reports(worker, worker.variant, successful_report(worker))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark.subprocess, 'run', launch)
    benchmark.main(cli(tmp_path, model, '--activation-bits', '6', '--method', 'turboboa'))
    assert (output/'results.json').read_text() == 'existing A8 results'
    rows = json.loads((root/'results.json').read_text())
    assert [(r['case'], r['weight_bits'], r['activation_bits']) for r in rows] == [
        ('BF16', 16, 16), ('TurboBoA-W4A6', 4, 6), ('TurboBoA-W4A6+TRACER', 4, 6)]
    for row in rows:
        report = json.loads((root/row['reports'][0]).read_text())
        assert report['release_execution']['activation_bits'] == row['activation_bits']
        assert report['release_execution']['case'] == row['case']
    with pytest.raises(FileExistsError):
        benchmark.main(cli(tmp_path, model, '--activation-bits', '6'))


def test_existing_output_never_relabelled_or_overwritten(tmp_path, monkeypatch):
    path = tmp_path/'output'/'bf16'/'rank0'/'metrics.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"old": true}')
    monkeypatch.setattr(benchmark.subprocess, 'run', lambda *a, **kw: pytest.fail('Must not launch'))
    with pytest.raises(FileExistsError, match='new or empty'):
        benchmark.main(cli(tmp_path))
    assert path.read_text() == '{"old": true}'


@pytest.mark.parametrize('defect', ['partial', 'not_finite', 'failed', 'count', 'nan', 'negative_peak'])
def test_invalid_reports_never_become_speedups(tmp_path, defect):
    args = benchmark.parse_args(cli(tmp_path))
    report = successful_report(args)
    if defect == 'partial': report['measurement_complete'] = False
    if defect == 'not_finite': report['output_finite'] = False
    if defect == 'failed': report['status'] = 'failed'
    if defect == 'count': report['records'].pop()
    if defect == 'nan': report['summary']['median_seconds'] = float('nan')
    if defect == 'negative_peak': report['summary']['peak_allocated_bytes'] = -1
    paths = write_reports(args, 'gptq', report)
    before = paths[0].read_bytes()
    with pytest.raises(ValueError):
        benchmark.collect_result(args, 'gptq', 0)
    assert paths[0].read_bytes() == before


def test_cp4_requires_every_rank_and_uses_maximum_rank_peak(tmp_path):
    args = benchmark.parse_args(cli(tmp_path, 'LingBotV2_14B', '--topology', 'cp4', '--gpus', '0,1,2,3'))
    paths = write_reports(args, 'tracer', successful_report(args))
    report = json.loads(paths[-1].read_text())
    report['summary'].update(median_seconds=11, peak_allocated_bytes=3*2**30)
    paths[-1].write_text(json.dumps(report))
    row = benchmark.collect_result(args, 'tracer', 0)
    assert row['seconds'] == 11
    assert row['peak_gib'] == 3
    paths[-1].unlink()
    with pytest.raises(RuntimeError, match='Missing worker report'):
        benchmark.collect_result(args, 'tracer', 0)


def test_cp4_explicit_oom_survives_terminated_peers_without_metrics(tmp_path):
    args = benchmark.parse_args(cli(tmp_path, 'LingBotV2_14B', '--topology', 'cp4', '--gpus', '0,1,2,3'))
    path = benchmark.report_paths(args, 'bf16')[0]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='oom', error='OutOfMemoryError: CUDA out of memory')))
    row = benchmark.collect_result(args, 'bf16', 1)
    assert row['status'] == 'oom'
    assert len(row['missing_reports']) == 3
    assert row['seconds'] is row['peak_gib'] is row['speedup'] is None


@pytest.mark.parametrize('oom', [{'status': 'oom'}, {'error': 'OutOfMemoryError: CUDA out of memory'}])
def test_structured_oom_continues_other_variants_without_fabricated_ratio(tmp_path, monkeypatch, oom):
    args = benchmark.parse_args(cli(tmp_path))
    seen = []
    def launch(command, **kwargs):
        variant = command[command.index('--worker')-1]
        seen.append(variant)
        write_reports(args, variant, oom if variant == 'bf16' else successful_report(args))
        return SimpleNamespace(returncode=1 if variant == 'bf16' else 0)
    monkeypatch.setattr(benchmark.subprocess, 'run', launch)
    benchmark.main(cli(tmp_path))
    rows = json.loads((args.output/'results.json').read_text())
    assert seen == ['bf16', 'quant', 'tracer']
    assert [row['status'] for row in rows] == ['oom', 'ok', 'ok']
    assert all(row['speedup'] is None for row in rows)
    assert rows[0]['seconds'] is None and rows[0]['peak_gib'] is None


@pytest.mark.parametrize('method,bits', [('gptq',4),('gptq',3),('turboboa',3)])
def test_relative_paths_keep_callers_working_directory(tmp_path, monkeypatch, method, bits):
    monkeypatch.chdir(tmp_path)
    args = ['--model', 'HYWorld', '--method', method, f'--weight-bits={bits}', '--variant', 'quant', '--data-root', 'data',
            '--example-dir', 'example', '--output', 'output', '--official-root', 'official']
    parent = benchmark.parse_args(args)
    def launch(command, **kwargs):
        monkeypatch.chdir(kwargs['cwd'])
        child = benchmark.parse_args(command[2:])
        for name in ('data_root', 'example_dir', 'output', 'official_root', 'method', 'weight_bits'):
            assert getattr(child, name) == getattr(parent, name)
        write_reports(child, 'gptq', successful_report(child))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark.subprocess, 'run', launch)
    benchmark.main(args)
    assert (tmp_path/'output'/'results.json').is_file()


@pytest.mark.parametrize('model', MODELS)
def test_native_wrong_workload_is_not_accepted_even_if_all_trials_agree(tmp_path, model):
    args = benchmark.parse_args(cli(tmp_path, model))
    report = successful_report(args)
    report['summary']['output_shape'] = [3, 45, 480, 832]
    for record in report['records']:
        record['output_shape'] = report['summary']['output_shape']
    write_reports(args, 'gptq', report)
    with pytest.raises(ValueError, match='paper workload'):
        benchmark.collect_result(args, 'gptq', 0)


def test_shape_mismatch_cannot_produce_comparison(tmp_path):
    args = benchmark.parse_args(cli(tmp_path))
    write_reports(args, 'bf16', successful_report(args))
    base = benchmark.collect_result(args, 'bf16', 0)
    other = copy.deepcopy(base)
    other.update(variant='tracer', output_shape=[3, 157, 480, 832])
    with pytest.raises(ValueError, match='different shapes'):
        benchmark.save_results(args, [base, other])
    assert not (args.output/'results.json').exists()


def test_legacy_gptq_variant_selects_quantized_gptq(tmp_path):
    args = benchmark.parse_args(cli(tmp_path, 'HYWorld', '--variant', 'gptq'))
    assert (args.method, args.variant) == ('gptq', 'quant')
    assert args.weight_bits == 4
    argv = benchmark.worker_arguments(args, args.variant)
    assert flag(argv, '--method') == 'gptq'
    assert '/W4A8_GPTQ/' in flag(argv, '--quant-checkpoint')
    assert '--tracer-checkpoint' not in argv


@pytest.mark.parametrize('model,bits,act', PRECISIONS)
@pytest.mark.parametrize('method,label', [('gptq','GPTQ'), ('turboboa','TurboBoA')])
@pytest.mark.parametrize('variant', ['quant','tracer'])
def test_generated_arguments_parse_in_actual_model_entrypoint(tmp_path, monkeypatch, model, method, label, variant, bits, act):
    args = benchmark.parse_args(cli(tmp_path, model, '--method', method, '--variant', variant, '--weight-bits', str(bits),
                                     '--activation-bits', str(act)))
    command = benchmark.worker_arguments(args, variant)
    directory = args.data_root/model/f'W{bits}A{act}_{label}'
    if model.startswith('LingBot'):
        from tools.benchmark_end_to_end import parser, parse_case, resolve_model_args, quant_checkpoint, tracer_identity
        native = parser().parse_args(command[1:])
        assert resolve_model_args(native) == model
        assert native.methods == [label]
        assert native.bits == [bits]
        assert native.activation_bits == act
        assert native.backend == 'humming-cuda'
        assert parse_case(native.worker) == (label, bits, 'off', variant == 'tracer')
        assert quant_checkpoint(native,label,bits) == directory/'quant_model.pt'
        if variant == 'tracer':
            path = directory/'tracer.pt'
            path.parent.mkdir(parents=True)
            path.touch()
            assert tracer_identity(native,label,bits)['checkpoint'] == str(path)
        assert benchmark.report_paths(args, variant)[0] == args.output/variant/native.worker/'metrics.json'
    elif model == 'HYWorld':
        from runners.hyworld_quant import parse_args
        monkeypatch.setattr('sys.argv', ['runner', *command[command.index('--')+1:]])
        native = parse_args()
        assert native.method == method
        assert (native.weight_bit,native.act_bit) == (bits,act)
        assert native.quant_backend == 'humming-cuda'
        assert native.command == ('infer_tracer' if variant == 'tracer' else 'infer')
    else:
        from runners.matrixgame2_quant import parse_args
        native = parse_args(command[command.index('--')+1:])
        assert native.method == method
        assert (native.weight_bit,native.act_bit) == (bits,8)
        assert native.command == ('infer_tracer' if variant == 'tracer' else 'infer')
    if not model.startswith('LingBot'):
        assert Path(native.quant_checkpoint) == directory/'quant_model.pt'
        if variant == 'tracer':
            assert Path(native.tracer_checkpoint) == directory/'tracer.pt'
        else:
            assert native.tracer_checkpoint is None


@pytest.mark.parametrize('bits', [3,4])
def test_turboboa_result_records_method_and_case(tmp_path, bits):
    args = benchmark.parse_args(cli(tmp_path, 'LingBotV2_1_3B', '--method', 'turboboa', '--weight-bits', str(bits)))
    paths = write_reports(args, 'tracer', successful_report(args))
    row = benchmark.collect_result(args, 'tracer', 0)
    assert (row['method'],row['case']) == ('turboboa',f'TurboBoA-W{bits}+TRACER')
    assert (row['weight_bits'],row['activation_bits']) == (bits,8)
    metadata = json.loads(paths[0].read_text())['release_execution']
    assert metadata['method'] == 'turboboa'
    assert metadata['case'] == f'TurboBoA-W{bits}+TRACER'
    assert (metadata['weight_bits'],metadata['activation_bits']) == (bits,8)
    write_reports(args, 'bf16', successful_report(args))
    bf16 = benchmark.collect_result(args, 'bf16', 0)
    assert (bf16['case'],bf16['weight_bits'],bf16['activation_bits']) == ('BF16',16,16)
