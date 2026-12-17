"""Run inference and measure latency and peak GPU memory using external model and input assets."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = {'gptq': 'GPTQ', 'turboboa': 'TurboBoA'}
CASES = ('bf16', 'quant', 'tracer')


def variant_key(variant):
    return 'quant' if variant == 'gptq' else variant


def quant_case(method, weight_bits, activation_bits):
    # Published A8 benchmarks use the shorter W3/W4 labels.
    suffix = '' if activation_bits == 8 else f'A{activation_bits}'
    return f'{method}-W{weight_bits}{suffix}'


def case_name(args, variant):
    if variant == 'bf16':
        return 'BF16'
    label = quant_case(METHODS[args.method], args.weight_bits, args.activation_bits)
    return label + ('+TRACER' if variant == 'tracer' else '')


def benchmark_output(output, activation_bits):
    """Keep A8 paths stable and isolate the entire W4A6 run, including BF16."""
    return output/'W4A6' if activation_bits == 6 else output


def expected_shape(model):
    return [3, 81, 352, 640] if model == 'MatrixGame2' else [3, 77, 480, 832]

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['HYWorld','MatrixGame2','LingBotV2_1_3B','LingBotV2_14B'], required=True)
    p.add_argument('--method', choices=list(METHODS), default='gptq')
    p.add_argument('--weight-bits', type=int, choices=[3,4], default=4)
    p.add_argument('--activation-bits', type=int, choices=[6,8], default=8,
                   help='Default 8. W4A6 is available for HYWorld and LingBotV2_1_3B')
    p.add_argument('--variant', choices=['all',*CASES,'gptq'], default='all',
                   help='Quantized baseline or TRACER for --method; gptq is a legacy alias for quant')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--official-root', type=Path, help='Clean official upstream checkout for BF16')
    p.add_argument('--example-dir', type=Path, required=True, help='image.jpg; LingBot also needs prompt.txt, poses.npy, intrinsics.npy')
    p.add_argument('--output', type=Path, required=True, help='Output directory. W4A6 uses its W4A6 subdirectory')
    p.add_argument('--gpus', default='0', help='Physical device IDs, comma separated')
    p.add_argument('--topology', choices=['single','async-vae','cp4'], default='single')
    p.add_argument('--gpu-t5', action='store_true', help='Opt in to overlapped GPU T5 on LingBot CP4; CPU is the comparison default')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--base-checkpoint-alias', help='Original base path recorded in a relocated Matrix adapter')
    p.add_argument('--dry-run', action='store_true', help='Print resolved commands without loading weights, importing torch, or writing outputs')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.activation_bits == 6 and (a.weight_bits != 4 or a.model not in ('HYWorld','LingBotV2_1_3B')):
        p.error('--activation-bits 6 requires --weight-bits 4 and HYWorld or LingBotV2_1_3B')
    if a.variant == 'gptq' and a.method != 'gptq':
        p.error('--variant gptq requires --method gptq; use --variant quant for TurboBoA')
    a.variant = variant_key(a.variant)
    a.output=a.output.resolve(); a.data_root=a.data_root.resolve(); a.example_dir=a.example_dir.resolve()
    if not a.worker:
        # Workers receive the resolved output directory from the launcher.
        a.output = benchmark_output(a.output, a.activation_bits)
    if a.official_root: a.official_root=a.official_root.resolve()
    if a.gpu_t5 and a.topology!='cp4': p.error('--gpu-t5 requires LingBot CP4')
    if a.topology=='cp4' and not a.model.startswith('LingBot'): p.error('CP4 is a LingBot runtime')
    if a.base_checkpoint_alias and a.model != 'MatrixGame2':
        p.error('--base-checkpoint-alias is only supported for MatrixGame2')
    devices = [device.strip() for device in a.gpus.split(',')]
    if any(not device.isdigit() for device in devices) or len(set(devices)) != len(devices):
        p.error('--gpus must contain distinct nonnegative physical device IDs')
    a.gpus = ','.join(devices)
    if len(devices) != {'single':1,'async-vae':2,'cp4':4}[a.topology]:
        p.error('GPU count must match topology')
    if a.warmup < 0 or a.repeats < 1 or a.seed < 0:
        p.error('Need nonnegative warmup/seed and at least one measured repeat')
    if a.worker and (a.variant == 'all' or a.dry_run):
        p.error('Internal worker requires one variant and cannot use --dry-run')
    return a


def worker_arguments(a, variant, rank=None):
    """Resolve exactly the same command for execution and CPU-only inspection."""
    variant = variant_key(variant)
    config = json.loads((ROOT/'configs/inference.json').read_text())[a.model][variant]
    out = a.output/variant
    if rank is not None:
        out = out/f'rank{rank}'
    replacements = {'{data}': a.data_root, '{example}': a.example_dir,
                    '{official}': a.official_root or ROOT/'upstream', '{output}': out,
                    '{method}': METHODS[a.method], '{method_lower}': a.method,
                    '{weight_bits}': a.weight_bits, '{activation_bits}': a.activation_bits,
                    '{case}': case_name(a, variant)}
    argv = []
    for value in config:
        for token, replacement in replacements.items():
            value = value.replace(token, str(replacement))
        argv.append(value)
    def setarg(flag, value):
        if flag in argv:
            argv[argv.index(flag)+1] = str(value)
        else:
            argv.extend([flag, str(value)])
    setarg('--warmup', a.warmup)
    setarg('--repeats', a.repeats)
    setarg('--seed', a.seed)
    if a.model.startswith('LingBot'):
        setarg('--gpu', a.gpus.split(',')[rank] if rank is not None else a.gpus)
        script = 'benchmark_end_to_end.py'
    else:
        script = 'benchmark_native_models.py'
        i = argv.index('--')
        argv[i:i] = ['--allocator-policy', 'warm']
        if a.base_checkpoint_alias:
            setarg('--base-checkpoint-alias', a.base_checkpoint_alias)
    return [str(ROOT/'tools'/script), *argv]


def report_paths(a, variant):
    variant = variant_key(variant)
    roots = [a.output/variant/f'rank{rank}' for rank in range(4)] if a.topology == 'cp4' else [a.output/variant]
    if a.model.startswith('LingBot'):
        roots = [root/case_name(a, variant) for root in roots]
    return [root/'metrics.json' for root in roots]


def collect_result(a, variant, returncode):
    """Never present partial trials or failed/OOM workers as measured speedups."""
    variant = variant_key(variant)
    paths = report_paths(a, variant)
    reports = []
    missing = []
    for path in paths:
        if not path.is_file():
            missing.append(path)
        else:
            reports.append(json.loads(path.read_text()))
    row = dict(variant=variant, method='bf16' if variant == 'bf16' else a.method,
               weight_bits=16 if variant == 'bf16' else a.weight_bits,
               activation_bits=16 if variant == 'bf16' else a.activation_bits,
               case=case_name(a, variant), status='ok', seconds=None, peak_gib=None, speedup=None,
               reports=[str(path.relative_to(a.output)) for path in paths if path not in missing],
               memory_scope='maximum per-rank generation peak' if a.topology == 'cp4' else
                   'main-device generation peak; excludes decoder device' if a.topology == 'async-vae' else
                   'single-device generation peak')
    if any(r.get('status') == 'oom' or str(r.get('error', '')).startswith('OutOfMemoryError:') for r in reports):
        row.update(status='oom', error='CUDA out of memory; no timing or ratio reported')
        # torchrun may terminate peers before they can write a report.
        if missing:
            row['missing_reports'] = [str(path.relative_to(a.output)) for path in missing]
        return row
    if missing:
        raise RuntimeError(f'Missing worker report: {missing[0]} (exit {returncode})')
    if returncode:
        raise RuntimeError(f'{variant} exited {returncode}; see reports under {a.output/variant}')
    for path, report in zip(paths, reports):
        if (report.get('status', 'ok') != 'ok' or report.get('error') or
                report.get('measurement_complete') is not True or report.get('output_finite') is not True):
            raise ValueError(f'Incomplete or invalid measurement: {path}')
        summary = report['summary']
        records = report.get('records', [])
        if (summary['repeats'] != a.repeats or len(records) != a.warmup+a.repeats or
                sum(r['phase'] == 'measured' for r in records) != a.repeats or
                sum(r['phase'] == 'warmup' for r in records) != a.warmup):
            raise ValueError(f'Trial count differs from requested protocol: {path}')
        for field in ('median_seconds', 'peak_allocated_bytes'):
            if not math.isfinite(summary[field]) or summary[field] <= 0:
                raise ValueError(f'Invalid {field}: {path}')
        shape = expected_shape(a.model)
        if (summary['output_shape'] != shape or
                any(r.get('output_shape') != shape for r in records)):
            raise ValueError(f'Output does not match the configured paper workload {shape}: {path}')
    if len({tuple(r['summary']['output_shape']) for r in reports}) != 1:
        raise ValueError('Distributed worker output shapes differ')
    # Add runtime metadata only after all reports have passed validation.
    for path, report in zip(paths, reports):
        report['release_execution'] = dict(model=a.model, method=row['method'], case=row['case'],
            weight_bits=row['weight_bits'], activation_bits=row['activation_bits'], topology=a.topology,
            physical_gpus=a.gpus, seed=a.seed, warmup=a.warmup, repeats=a.repeats, gpu_t5=a.gpu_t5)
        if a.model.startswith('LingBot'):
            report['protocol']['t5_initial_device'] = 'cpu'
            report['protocol']['t5_device'] = 'cuda' if a.gpu_t5 else 'cpu'
        path.write_text(json.dumps(report, indent=2)+'\n')
    row.update(seconds=max(r['summary']['median_seconds'] for r in reports),
               peak_gib=max(r['summary']['peak_allocated_bytes'] for r in reports)/2**30,
               output_shape=reports[0]['summary']['output_shape'])
    return row


def save_results(a, rows):
    valid = [row for row in rows if row['status'] == 'ok']
    if len({tuple(row['output_shape']) for row in valid}) > 1:
        raise ValueError('Variants generated different shapes; cannot compare their performance')
    baseline = next((r['seconds'] for r in valid if r['variant'] == 'bf16'), None)
    for row in rows:
        row['speedup'] = baseline/row['seconds'] if baseline and row['status'] == 'ok' else None
    (a.output/'results.json').write_text(json.dumps(rows, indent=2)+'\n')


def main(argv=None):
    raw_args = list(sys.argv[1:] if argv is None else argv)
    a = parse_args(raw_args)
    if not a.worker:
        variants = list(CASES) if a.variant == 'all' else [a.variant]
        if a.dry_run:
            ranks = range(4) if a.topology == 'cp4' else [None]
            print(json.dumps(dict(model=a.model, method=a.method, topology=a.topology, physical_gpus=a.gpus,
                weight_bits=a.weight_bits, activation_bits=a.activation_bits,
                gpu_t5=a.gpu_t5, warmup=a.warmup, repeats=a.repeats, seed=a.seed,
                execution='plan only; assets and GPU availability not checked',
                commands=[dict(variant=v, rank=r, argv=worker_arguments(a,v,r))
                          for v in variants for r in ranks]), indent=2))
            return
        if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
            raise FileExistsError(f'Output must be new or empty: {a.output}; existing runs are never overwritten')
        a.output.mkdir(parents=True, exist_ok=True)
        rows = []
        for variant in variants:
            cmd = [sys.executable]
            if a.topology == 'cp4':
                cmd += ['-m','torch.distributed.run','--standalone','--nproc-per-node=4']
            # The final variant overrides either --variant x or --variant=x.
            cmd += [str(Path(__file__).resolve()), *raw_args, '--variant', variant, '--worker']
            # Workers run from ROOT; preserve paths resolved in the caller's cwd.
            cmd += ['--data-root', str(a.data_root), '--example-dir', str(a.example_dir),
                    '--output', str(a.output)]
            if a.official_root:
                cmd += ['--official-root', str(a.official_root)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, OMP_NUM_THREADS='8',
                       MKL_NUM_THREADS='8', PYTHONNOUSERSITE='1')
            env.pop('PYTHONPATH', None)
            result = subprocess.run(cmd, env=env, cwd=ROOT, check=False)
            rows.append(collect_result(a, variant, result.returncode))
            save_results(a, rows)
            print(json.dumps(rows[-1]), flush=True)
        return
    if a.topology=='cp4':
        rank=int(os.environ['LOCAL_RANK'])
        os.environ['CUDA_VISIBLE_DEVICES']=a.gpus.split(',')[rank]
        os.environ['LOCAL_RANK']='0'
        os.environ['NCCL_P2P_DISABLE']='1'
    else: os.environ['CUDA_VISIBLE_DEVICES']=a.gpus
    if a.topology=='async-vae': os.environ['TRACER_VAE_DECODER_DEVICE']='1'
    else:
        os.environ.pop('TRACER_VAE_DECODER_DEVICE', None)
    os.environ['TRACER_HYWORLD_VAE_OPTIMIZE']='1'
    os.environ['TRACER_MATRIX_VAE_OPTIMIZE']='1'
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU inference requires a CUDA-enabled PyTorch installation and visible GPU')
    if a.variant != 'bf16' and torch.cuda.get_device_capability(0) != (8, 9):
        raise RuntimeError('This release uses Humming W3A8/W4A8/W4A6 inference for Ada SM89 GPUs only')
    torch.set_num_threads(8)
    if a.topology=='cp4': torch.distributed.init_process_group('nccl')
    from evaluation import end_to_end
    measure=end_to_end.measure_generation
    def warm_measure(*args,**kw):
        kw['allocator_policy']='warm'
        return measure(*args,**kw)
    end_to_end.measure_generation=warm_measure
    if a.model.startswith('LingBot'):
        import runners.lingbot_v2_quant as native
        import runners.official_lingbot as official
        def wrap(build):
            def configured(*args,**kw):
                value=build(*args,**kw); pipe=value[0]
                from runners.lingbot_runtime import configure_lingbot
                configure_lingbot(pipe)
                if a.topology=='cp4':
                    from runners.lingbot_context_parallel import configure_context_parallel
                    from runners.lingbot_spatial_vae import configure_spatial_vae
                    configure_context_parallel(pipe)
                    configure_spatial_vae(pipe,halo=8,decode_enabled=True)
                    if a.gpu_t5:
                        from runners.lingbot_gpu_text import configure_gpu_text
                        configure_gpu_text(pipe,device='cuda:0',offload=False)
                return value
            return configured
        native.build_pipeline=wrap(native.build_pipeline)
        official.build_pipeline=wrap(official.build_pipeline)
    rank = int(os.environ['RANK']) if a.topology == 'cp4' else None
    sys.argv = worker_arguments(a, a.variant, rank)
    try: runpy.run_path(sys.argv[0],run_name='__main__')
    finally:
        if a.topology=='cp4':torch.distributed.destroy_process_group()

if __name__=='__main__':main()
