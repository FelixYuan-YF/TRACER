#!/usr/bin/env python3
"""Measure HYWorld/Matrix native runners; forward runner arguments after --.

Example: --runner matrixgame2 --report result.json -- bf16 --output-dir ...
Each invocation is one fresh-process case. Run cases sequentially on one GPU.
No automatic speedup is produced: compare only identical workload/cache policies.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner',choices=['hyworld','matrixgame2'],required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--allocator-policy',choices=['clear_each_trial','warm'],
                        default='clear_each_trial',help='Legacy per-trial clearing or service-style warm allocator')
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    opts=parser.parse_args()
    argv=opts.arguments[1:] if opts.arguments[:1]==['--'] else opts.arguments
    if not argv:parser.error('Supply native runner arguments after --')
    if not any(v in argv for v in ('bf16','infer','infer_tracer')):
        parser.error('Only inference can be benchmarked')
    import numpy as np
    import torch
    from evaluation.end_to_end import measure_generation,summary
    from tools.benchmark_end_to_end import git_metadata, source_signature
    report=dict(runner=opts.runner,arguments=argv,records=[],measurement_complete=False,
        allocator_policy=opts.allocator_policy,
        scope='preprocessing, encoders, denoising, KV work, VAE decode; excludes model loading and video export',
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        **git_metadata(ROOT))
    from quant.causal_runtime import optimization_settings
    report['source_signature']=source_signature()
    report['optimization_environment']=optimization_settings()
    diagnostics = lambda: {}
    def write():
        opts.report.parent.mkdir(parents=True,exist_ok=True)
        opts.report.write_text(json.dumps(report,indent=2,default=str)+'\n')
    def measure(call,model):
        if report['records']:raise ValueError('Benchmark accepts exactly one input sample; pass --limit 1')
        def record(row):
            row.update(diagnostics())
            report['records'].append(row);write();print(json.dumps(row),flush=True)
        video,records=measure_generation(call,before_trial=lambda:None,warmup=opts.warmup,repeats=opts.repeats,on_record=record,allocator_policy=opts.allocator_policy)
        if not torch.isfinite(video).all():raise ValueError('Non-finite decoded video')
        report.update(summary=summary(records),output_finite=True,measurement_complete=True)
        write()
        return video
    family=argv[0] if opts.runner=='optional' else opts.runner
    if family.startswith('matrixgame2'):
        import runners.matrixgame2_runtime as runtime
        root=ROOT/'third_party/model_backends/matrix_game2'
        source=json.loads((root/'UPSTREAM.json').read_text())
        for entry in source['files']:
            if hashlib.sha256((root/entry['path']).read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError('Bundled official Matrix source differs: '+entry['path'])
        report['upstream']=dict(repository=source['repository'],revision=source['revision'],verified_files=len(source['files']))
        original=runtime.run_pipeline
        def measured(rt,sample,args,*,prompt_index,decode=True):
            if not decode:raise ValueError('Benchmark requires VAE decode')
            report['configuration']=vars(args)
            report['implementation']=getattr(rt, 'official_source', {'kind':'bundled-harness-init','vae_compile':args.compile_vae})
            report['vae_layout']=getattr(rt.pipeline, '_tracer_vae_layout', None)
            report['vae_optimizations']=getattr(rt.pipeline, '_tracer_vae_optimizations', None)
            active=args.command in ('infer','infer_tracer') and args.quant_backend!='reference'
            report['runtime_optimizations']=optimization_settings() if active else {key:False for key in optimization_settings()}
            if args.command == 'bf16' and runtime.cache_runtime_enabled(args):
                settings=optimization_settings()
                for key in ('TRACER_HOST_KV_INDICES', 'TRACER_SKIP_UNUSED_KV_REFRESH'):
                    report['runtime_optimizations'][key]=settings[key]
            video=measure(lambda:original(rt,sample,args,prompt_index=prompt_index,return_tensor=True),rt.model)
            if hasattr(rt, 'official_source'):
                from runners.official_matrixgame2 import provenance
                if provenance(rt.backend.root)!=rt.official_source:
                    raise RuntimeError('Official Matrix source changed during inference')
            return runtime.save_video(video.permute(1,0,2,3),args,prompt_index)
        runtime.run_pipeline=measured
    elif family=='hyworld':
        import runners.hyworld_quant as runtime
        original=runtime.build_runner
        def build(args):
            runner,utils,root=original(args)
            report['configuration']=vars(args)
            report['upstream']=getattr(runner,'_tracer_official_source',None)
            report['text_encoder_offload']=getattr(runner.pipe,'_tracer_text_encoder_offload_settings',None)
            report['vae_optimizations']=getattr(runner.pipe,'_tracer_vae_optimizations',None)
            report['official_compatibility']=getattr(runner,'_tracer_official_compatibility',None)
            report['resolution_adapter']=getattr(runner.pipe, '_tracer_resolution', None)
            report['history_adapter']=getattr(runner.pipe, '_tracer_history_policy', None)
            active=args.command in ('infer','infer_tracer') and args.quant_backend!='reference'
            report['runtime_optimizations']=optimization_settings() if active else {key:False for key in optimization_settings()}
            write()  # Preserve successful loading/provenance even if generation fails.
            predict=runner.predict
            def measured(*a,**kw):
                nonlocal diagnostics
                from evaluation.hyworld_memory import snapshot
                diagnostics = lambda: {'residency': snapshot(runner.pipe),
                                      'history_trace': list(getattr(runner.pipe, '_tracer_history_trace', []))}
                report['residency_before_generation'] = snapshot(runner.pipe)
                from quant.humming_linear import HummingDiffusersFFN
                report['hyworld_runtime'] = dict(
                    self_attention_backend='sageattn' if report['upstream'] else
                        getattr(runner.pipe.transformer, '_tracer_self_attention_backend', 'sdpa'),
                    fused_diffusers_ffns=sum(isinstance(m, HummingDiffusersFFN)
                                            for m in runner.pipe.transformer.modules()))
                last={}
                def call():
                    result=predict(*a,**kw);last['result']=result
                    frames=np.asarray(result['video'][0])
                    return torch.from_numpy(frames).permute(3,0,1,2)
                measure(call,runner.pipe.transformer)
                return last['result']
            runner.predict=measured
            return runner,utils,root
        runtime.build_runner=build
    else:parser.error('Optional runner model must be hyworld or matrixgame2')
    module={'hyworld':'runners.hyworld_quant','matrixgame2':'runners.matrixgame2_quant'}[opts.runner]
    sys.argv=[module,*argv]
    write()
    try:
        importlib.import_module(module).main()
        report['export_complete']=True;write()
    except Exception as error:
        report['error']=f'{type(error).__name__}: {error}';write();raise


if __name__=='__main__':main()
