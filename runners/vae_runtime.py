"""Inference-only VAE layout, single-rank communication and decoder settings.

Encoder precision/operations and temporal caches remain upstream. Runtime
adapters leave the vendored model sources unchanged. Environment switches are
startup settings; compare enabled/disabled configurations in fresh processes.
"""
from quant.runtime_env import get_env
import os
import sys
import torch

def _decoder_compile_cache(module, method):
    original = getattr(module, method)
    limit = max(64, torch._dynamo.config.cache_size_limit)

    def decode(*args, **kwargs):
        with torch._dynamo.config.patch(cache_size_limit=limit):
            return original(*args, **kwargs)
    setattr(module, method, torch._dynamo.disable(decode, recursive=False))
    return limit

def configure_matrix_vae(runtime, args, *, compiled):
    enabled = args.command in ('bf16', 'infer', 'infer_tracer') and compiled and (get_env('TRACER_MATRIX_VAE_OPTIMIZE', '1') != '0')
    settings = dict(enabled=enabled, decoder_only=True, compiler_cache_limit=torch._dynamo.config.cache_size_limit)
    if enabled:
        settings['compiler_cache_limit'] = _decoder_compile_cache(runtime.pipeline.vae_decoder, 'forward')
    decoder_device = get_env('TRACER_VAE_DECODER_DEVICE')
    if decoder_device is not None and args.command in ('bf16', 'infer', 'infer_tracer'):
        from runners.matrix_split_decode import install
        settings['split_decode'] = install(runtime, decoder_device=int(decoder_device), synchronous=get_env('TRACER_VAE_DECODE_SYNC', '0') == '1')
    runtime.pipeline._tracer_vae_optimizations = settings
    return settings

def configure_hyworld_vae(runner, args):
    pipe = runner.pipe
    requested = getattr(args, 'command', 'bf16') in ('bf16', 'infer', 'infer_tracer') and get_env('TRACER_HYWORLD_VAE_OPTIMIZE', '1') != '0'
    world_size = torch.distributed.get_world_size() if requested and torch.distributed.is_initialized() else None
    enabled = requested and world_size == 1
    settings = dict(enabled=enabled, requested=requested, world_size=world_size, decoder_only=True, compiler_cache_limit=torch._dynamo.config.cache_size_limit)
    pipe._tracer_vae_optimizations = settings
    if not enabled:
        return settings
    module = next((sys.modules[cls.__module__] for cls in type(pipe).__mro__ if hasattr(sys.modules[cls.__module__], 'gather_results')))
    original_gather = module.gather_results

    def gather(local_result, dim, world_size):
        if world_size == 1:
            return local_result
        return original_gather(local_result, dim, world_size)
    module.gather_results = gather
    attention = []
    # HY-World wraps both the image encoder and video decoder in distributed
    # attention. A one-rank gather returns the input and needlessly starts NCCL.
    for name, layer in pipe.vae.named_modules():
        if type(layer).__name__ == 'WanAttentionBlock' and hasattr(layer, 'old_forward'):
            layer.forward = layer.old_forward
            attention.append(name)
    torch.nn.utils.convert_conv3d_weight_memory_format(pipe.vae.decoder, torch.channels_last_3d)
    original_decode = pipe.vae.decode

    def decode(*args, **kwargs):
        with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=torch.backends.cudnn.deterministic, allow_tf32=torch.backends.cudnn.allow_tf32):
            return original_decode(*args, **kwargs)
    pipe.vae.decode = torch._dynamo.disable(decode, recursive=False)
    settings.update(decoder_only=False, channels_last_3d=True, cudnn_benchmark=True,
                    single_rank_output_gather_removed=True, single_rank_attention_gather_removed=attention)
    decoder_device = get_env('TRACER_VAE_DECODER_DEVICE')
    if decoder_device is not None:
        from runners.hy_split_decode import install
        settings['split_decode'] = install(runner, decoder_device=int(decoder_device), synchronous=get_env('TRACER_VAE_DECODE_SYNC', '0') == '1')
    return settings
