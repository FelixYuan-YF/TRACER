#!/usr/bin/env python3
"""Measure LingBot inference latency and peak GPU memory.

Each case runs in a fresh process. Timing covers pipeline.generate through
decoded video. Model loading and video export are excluded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark import benchmark_output, quant_case


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def git_metadata(root):
    """Record the benchmark checkout only, never a source archive's parent repo."""
    unknown = dict(git_commit=None, git_dirty=None)
    if not (root / '.git').exists():
        return unknown

    def git(*args):
        return subprocess.check_output(
            ['git', '--git-dir=.git', '--work-tree=.', *args], cwd=root, stderr=subprocess.DEVNULL)

    try:
        commit = git('rev-parse', 'HEAD').strip().decode('ascii')
        return dict(git_commit=commit, git_dirty=bool(git('status', '--porcelain')))
    except (OSError, subprocess.CalledProcessError):
        return unknown


def source_signature():
    paths={Path(__file__).resolve(), ROOT/'benchmark.py', ROOT/'configs/inference.json',
           ROOT/'evaluation/end_to_end.py', ROOT/'evaluation/hyworld_memory.py'}
    for folder in ('quant','runners','third_party/model_backends/experiments', 'third_party/model_backends/matrix_game2',
                   'third_party/model_backends/quant_videogen'):
        paths.update(p for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.cu','.cuh','.cpp','.h'))
    digest=hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='Output directory. W4A6 uses its W4A6 subdirectory')
    p.add_argument('--model',choices=['lingbot_v2_1_3b','lingbot_v2'],default='lingbot_v2_1_3b')
    p.add_argument('--sample-shift',type=float)
    p.add_argument('--methods',nargs='+',choices=['GPTQ','TurboBoA'],default=['GPTQ'])
    p.add_argument('--bits',type=int,nargs='+',choices=[3,4],default=[4])
    p.add_argument('--activation-bits',type=int,choices=[6,8],default=8,
                   help='Default 8. W4A6 requires --model lingbot_v2_1_3b and --bits 4')
    p.add_argument('--backend',choices=['reference','integer','nunchaku-cuda','humming-cuda'],default='nunchaku-cuda')
    p.add_argument('--frame-num',type=int,default=157)
    p.add_argument('--size',default='480*832')
    p.add_argument('--chunk-size',type=int,default=4)
    p.add_argument('--local-attn-size',type=int,default=5,help='Total latent-frame KV window; -1 for full history')
    p.add_argument('--sink-size',type=int,default=1,help='Initial latent frames retained inside the window')
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--gpu',default='0')
    p.add_argument('--t5-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--checkpoint-dir')
    p.add_argument('--shared-checkpoint-dir',default=str(ROOT/'pretrained_models/robbyant/lingbot-world-v2-14b-causal-fast'))
    p.add_argument('--quant-root', help='Model directory containing the quantized weights and TRACER corrections')
    p.add_argument('--example-dir',default=str(ROOT/'third_party/model_backends/experiments/LingBot-v2/examples/shiba_wasd_1min'))
    p.add_argument('--tracer-modes',nargs='+',choices=['off','on'],default=['off'],
                   help='Enable or disable TRACER corrections for quantized cases')
    p.add_argument('--tracer-root', help='Optional override for TRACER corrections (defaults to --quant-root)')
    p.add_argument('--bf16-implementation', choices=['official','bundled'], default='official',
                   help='Load BF16 from a separate official checkout or the bundled source')
    from runners.official_lingbot import DEFAULT_ROOT
    p.add_argument('--official-root', default=DEFAULT_ROOT)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    from quant.kv_cache_options import add_kv_options
    add_kv_options(p, benchmark=True)
    p.set_defaults(kv_keep_recent_chunks=0)
    return p


def resolve_model_args(args):
    small = args.model == 'lingbot_v2_1_3b'
    if args.activation_bits == 6 and (not small or any(bits != 4 for bits in args.bits)):
        raise ValueError('--activation-bits 6 requires --model lingbot_v2_1_3b and --bits 4')
    if args.worker and args.worker not in case_names(args):
        raise ValueError('Worker case does not match the requested methods, precision or modes')
    family = 'LingBotV2_1_3B' if small else 'LingBotV2_14B'
    if args.checkpoint_dir is None:
        args.checkpoint_dir = str(ROOT / 'pretrained_models/robbyant' / ('lingbot-world-v2-1.3b-causal-fast' if small else 'lingbot-world-v2-14b-causal-fast'))
    if args.quant_root is None: args.quant_root = str(ROOT / family)
    if args.tracer_root is None: args.tracer_root = args.quant_root
    if args.sample_shift is None: args.sample_shift = 5.0 if small else 10.0
    return family


def case_names(args):
    return ['BF16']+[quant_case(method,bits,args.activation_bits)+('' if adapter=='off' else '+TRACER')
                    +('' if mode=='off' else '@'+mode)
                    for method in args.methods for bits in args.bits
                    for adapter in args.tracer_modes for mode in args.kv_cache_modes]


def parse_case(name):
    worker_name, _, kv_mode = name.partition('@')
    adapted = worker_name.endswith('+TRACER')
    worker_name = worker_name.removesuffix('+TRACER').removesuffix('A6')
    method,bits = ('BF16',16) if worker_name=='BF16' else (worker_name.rsplit('-W',1)[0],int(worker_name.rsplit('-W',1)[1]))
    if method=='BF16' and (adapted or kv_mode):
        raise ValueError('BF16 reference must remain unadapted with raw KV')
    return method,bits,kv_mode or 'off',adapted


def quant_checkpoint(args, method, bits):
    return Path(args.quant_root)/f'W{bits}A{args.activation_bits}_{method}'/'quant_model.pt'


def tracer_identity(args, method, bits):
    path=(Path(args.tracer_root)/f'W{bits}A{args.activation_bits}_{method}'/'tracer.pt').resolve()
    return dict(mode='tracer-only',checkpoint=str(path),sha256=sha(path))


def tracer_runtime(model, expected):
    from quant.tracer import TracerLinear
    modules=[m for m in model.modules() if isinstance(m,TracerLinear)]
    if bool(modules) != expected or any(not m.enabled for m in modules):
        raise ValueError('Loaded TRACER state disagrees with requested benchmark case')
    return dict(module_count=len(modules),ranks=sorted({m.rank for m in modules}),
        base_types=sorted({type(m.base).__name__ for m in modules}),
        parameter_bytes=sum(p.numel()*p.element_size() for m in modules for p in (m.A,m.B)))


def worker(args):
    family=resolve_model_args(args)
    import torch
    import runners.lingbot_v2_quant as native
    from evaluation.end_to_end import measure_generation, summary
    torch.set_num_threads(args.threads)
    from quant.kv_cache_options import kv_protocol, kv_runner_flags, attention_context
    method,bits,kv_mode,adapted = parse_case(args.worker)
    official = method == 'BF16' and args.bf16_implementation == 'official'
    adapter = tracer_identity(args,method,bits) if adapted else False
    case_dir=args.output/args.worker
    case_dir.mkdir(parents=True,exist_ok=True)
    report_path=case_dir/'metrics.json'
    props=torch.cuda.get_device_properties(0)
    protocol=dict(model=family,size=args.size,exact_size=True,
        requested_frames=args.frame_num,chunk_size=args.chunk_size,fps=16,batch_size=1,
        infer_mode='causal_fast',timesteps_index=[0,250,500,750],sample_shift=args.sample_shift,
        seed=args.seed,attention_context=attention_context(args),kv_cache=kv_protocol(args,kv_mode),tracer=adapter,t5_device=args.t5_device,
        threads=args.threads,warmup=args.warmup,repeats=args.repeats,
        timing='synchronized wall clock: pipeline.generate through decoded GPU video; no loading or file encoding',
        prompt_cache='cleared before every generation',
        memory='absolute torch CUDA peak; includes warmup and measured generation, model residency and prepared layout; excludes model loading',
        peak_allocator_reserved='reported separately',process_memory='NVML sampled per-process, optional, not exact peak',
        checkpoint_dir=str(Path(args.checkpoint_dir).resolve()),shared_checkpoint_dir=str(Path(args.shared_checkpoint_dir).resolve()))
    from quant.causal_runtime import optimization_settings
    protocol['runtime_optimizations'] = {name: False for name in optimization_settings()} if official else optimization_settings()
    from runners.official_lingbot import provenance, build_pipeline as official_build
    implementation = provenance(args.official_root) if official else dict(kind='bundled')
    hardware=dict(gpu=props.name,uuid=str(getattr(props,'uuid','unknown')),
        total_memory_bytes=props.total_memory,sm=f'{props.major}.{props.minor}',
        torch=torch.__version__,torch_cuda=torch.version.cuda)
    example=Path(args.example_dir)
    sample_signature={name:sha(example/name) for name in ('image.jpg','prompt.txt','poses.npy','intrinsics.npy')}
    report=dict(case=args.worker,method=method,bits=bits,backend='reference' if method=='BF16' else args.backend,
        activation_bits=16 if method=='BF16' else args.activation_bits,
        status='running',protocol=protocol,hardware=hardware,sample_signature=sample_signature,
        implementation=implementation,
        source_signature=source_signature(),
        records=[],**git_metadata(ROOT))
    write_json(report_path,report)
    build=native.build_pipeline
    calls=0
    def instrumented_build(run_args):
        pipeline,cfg,max_area,utils=official_build(run_args,args.official_root) if official else build(run_args)
        protocol['fps']=int(cfg.sample_fps)
        generate=pipeline.generate
        def measured(*a,**kw):
            nonlocal calls
            calls+=1
            if calls!=1: raise ValueError('This paired benchmark expects exactly one input sample')
            report['tracer_runtime'] = tracer_runtime(pipeline.model,adapted)
            def prepare():
                pipeline._t5_cache.clear()
            def record(row):
                row['kv_storage'] = list(getattr(pipeline, 'last_kv_stats', []))
                report['records'].append(row)
                write_json(report_path,report)
                print(json.dumps(dict(case=args.worker,**row)),flush=True)
            video,records=measure_generation(lambda:generate(*a,**kw),before_trial=prepare,
                warmup=args.warmup,repeats=args.repeats,on_record=record)
            if not torch.isfinite(video).all().item():
                raise ValueError('Generated video contains non-finite values')
            report['output_finite'] = True
            actual=list(video.shape)
            height,width=map(int,args.size.split('*'))
            if actual != [3,args.frame_num,height,width]:
                raise ValueError(f'Output differs from paper setting: requested {[3,args.frame_num,height,width]}, got {actual}')
            report['summary']=summary(records)
            report['generated_duration_seconds']=actual[1]/protocol['fps']
            report['measurement_complete']=True
            write_json(report_path,report)
            return video
        pipeline.generate=measured
        return pipeline,cfg,max_area,utils
    native.build_pipeline=instrumented_build
    argv=['--model-variant','lingbot_v2','--checkpoint-dir',args.checkpoint_dir,
        '--shared-checkpoint-dir',args.shared_checkpoint_dir,'--example-dir',args.example_dir,
        '--size',args.size,'--exact-size','--frame-num',str(args.frame_num),'--chunk-size',str(args.chunk_size),
        '--infer-mode','causal_fast','--sample-shift',str(args.sample_shift),'--seed',str(args.seed),'--output-dir',str(case_dir/'video'),
        '--limit','1','--local-attn-size',str(args.local_attn_size),'--sink-size',str(args.sink_size)]
    argv += kv_runner_flags(args,kv_mode)
    if args.t5_device=='cpu': argv+=['--t5-cpu']
    if method!='BF16':
        checkpoint=quant_checkpoint(args,method,bits)
        argv+=['--quant-checkpoint',str(checkpoint),'--quant-backend',args.backend,
            '--method',method.lower(),'--weight-bit',str(bits),'--act-bit',str(args.activation_bits)]
        report['quant_checkpoint']=str(checkpoint.resolve())
    if adapted:
        argv+=['--tracer-checkpoint',adapter['checkpoint']]
        if method in ('GPTQ','TurboBoA'): argv+=['--tracer-only']
    try:
        if method in ('BF16','GPTQ','TurboBoA'):
            sys.argv=['runners.lingbot_v2_quant','bf16' if method=='BF16' else 'infer_tracer' if adapted else 'infer',
                '--lingbot-model-size','1.3b' if args.model=='lingbot_v2_1_3b' else '14b',*argv]
            native.main()
        if not report.get('measurement_complete'): raise RuntimeError('No complete generation measured')
        if official and provenance(args.official_root) != implementation:
            raise RuntimeError('Official source changed during measurement')
        report['status']='ok'
    except Exception as error:
        report['status']='oom' if isinstance(error,torch.cuda.OutOfMemoryError) else 'failed'
        report['error']=f'{type(error).__name__}: {error}'
        write_json(report_path,report)
        raise
    write_json(report_path,report)


def export(output,cases,*,allow_kv_difference=False,allow_tracer_difference=False,allow_official_baseline=False):
    import csv
    from evaluation.end_to_end import compare_cases
    rows=compare_cases(cases,allow_kv_difference=allow_kv_difference,allow_tracer_difference=allow_tracer_difference,
                       allow_official_baseline=allow_official_baseline)
    write_json(output/'results.json',dict(cases=cases,comparison=rows,
        caution='Single example; report repeats and dispersion. Never replace end-to-end ratios with layer benchmarks.'))
    columns=['case','status','median_seconds','min_seconds','max_seconds','stdev_seconds',
        'peak_allocated_gib','peak_reserved_gib','speedup','memory_ratio','memory_saved_percent']
    flattened=[]
    for row in rows:
        v={k:row.get(k) for k in columns}
        for source,target in [('peak_allocated_bytes','peak_allocated_gib'),('peak_reserved_bytes','peak_reserved_gib')]:
            v[target]=row[source]/2**30 if source in row else None
        flattened.append(v)
    with (output/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(flattened)
    protocol=cases[0]['protocol']
    tracer_context='TRACER per case' if any(c['protocol']['tracer'] for c in cases) else 'TRACER disabled'
    baseline_label = 'official BF16' if cases[0].get('implementation',{}).get('kind') == 'official' else 'bundled BF16 (ablation)'
    context=(f"Baseline={baseline_label}; {protocol['model']}; {protocol['size']}; {protocol['requested_frames']} frames; "
             f"{protocol['fps']} FPS; {tracer_context}; T5 on {protocol['t5_device']}; "
             f"warmup={protocol['warmup']}, measured repeats={protocol['repeats']}. "
             f"KV context={protocol['attention_context']}. "
             'Single input; peak includes warmup and measured calls.')
    if protocol['warmup']==0:
        context+=' First generation included: not steady-state latency.'
    if protocol['repeats']==1:
        context+=' Preliminary single-trial result; no variance estimate.'
    lines=[context, '', '| Method | Time (s) | Peak allocated (GiB) | Speedup | Memory ratio |',
           '|---|---:|---:|---:|---:|']
    tex=['% '+context, 'Method & Time (s) & Peak (GiB) & Speedup & Memory ratio \\\\','\\hline']
    for row in flattened:
        if row['status']=='ok':
            cells=[row['case'],f"{row['median_seconds']:.3f}",f"{row['peak_allocated_gib']:.3f}",f"{row['speedup']:.3f}x",f"{row['memory_ratio']:.3f}x"]
        else: cells=[row['case'],row['status'],'--','--','--']
        lines.append('| '+' | '.join(cells)+' |')
        tex.append(' & '.join(cells)+' \\\\')
    (output/'results.md').write_text('\n'.join(lines)+'\n')
    (output/'results.tex').write_text('\n'.join(tex)+'\n')


def main():
    args=parser().parse_args()
    resolve_model_args(args)
    from quant.kv_cache_options import validate_kv_options
    for mode in args.kv_cache_modes: validate_kv_options(args,mode)
    args.output=args.output.resolve()
    if args.warmup<0 or args.repeats<1 or args.threads<1 or args.seed<0 or args.chunk_size<1:
        raise ValueError('Invalid repetition/thread/seed settings')
    # Whole latent chunks avoid silently shortening the reported video.
    if args.frame_num<1 or (args.frame_num-1)%4 or ((args.frame_num-1)//4+1)%args.chunk_size:
        raise ValueError('frame-num must represent whole latent chunks (13, 29, ..., 157 for chunk-size 4)')
    if args.worker:
        worker(args);return
    args.output = benchmark_output(args.output,args.activation_bits)
    args.output.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('resume','worker')}
    config['source_signature']=source_signature()
    if args.bf16_implementation == 'official':
        from runners.official_lingbot import provenance
        config['official_source'] = provenance(args.official_root)
    if 'on' in args.tracer_modes:
        config['tracer_checkpoints']={quant_case(method,bits,args.activation_bits):tracer_identity(args,method,bits)
            for method in args.methods for bits in args.bits}
    config_path=args.output/'benchmark_config.json'
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text())!=config:
            raise ValueError('Output exists or resume configuration/source differs; choose a fresh output directory')
    else:
        write_json(config_path,config)
    names=case_names(args)
    if len(names)!=len(set(names)): raise ValueError('Duplicate cases')
    argv=[v for v in sys.argv[1:] if v!='--resume']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,PYTHONNOUSERSITE='1',
        OMP_NUM_THREADS=str(args.threads),MKL_NUM_THREADS=str(args.threads))
    cases=[]
    for name in names:
        dest=args.output/name;metrics=dest/'metrics.json'
        if metrics.exists():
            if not args.resume: raise FileExistsError(f'Refusing to overwrite {metrics}; use a fresh directory')
            prior=json.loads(metrics.read_text())
            if prior['status']=='ok':
                cases.append(prior);continue
            raise ValueError(f'Incomplete prior case {name}; use a fresh output directory')
        dest.mkdir(exist_ok=True)
        command=[sys.executable,str(Path(__file__).resolve()),*argv,'--output',str(args.output),'--worker',name]
        write_json(dest/'command.json',dict(argv=command,gpu=args.gpu,threads=args.threads))
        print(f'START {name}',flush=True)
        with (dest/'run.log').open('w') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if not metrics.exists():
            raise RuntimeError(f'{name} failed before measurement setup; see {dest / "run.log"}')
        case=json.loads(metrics.read_text())
        if result.returncode and case['status'] not in ('oom','failed'):
            case['status']='failed';case['error']=f'Worker exit {result.returncode}'
            write_json(metrics,case)
        cases.append(case)
        print(f'DONE {name}: {case["status"]}',flush=True)
        if cases[0]['status']=='ok': export(args.output,cases,allow_kv_difference=any(mode!='off' for mode in args.kv_cache_modes),
                                            allow_tracer_difference='on' in args.tracer_modes,
                                            allow_official_baseline=args.bf16_implementation=='official')
    if cases[0]['status']!='ok':
        write_json(args.output/'results.json',dict(cases=cases,comparison=None,error='BF16 reference failed; ratios unavailable'))
    if any(c['status']!='ok' for c in cases): raise SystemExit(1)

if __name__=='__main__': main()
