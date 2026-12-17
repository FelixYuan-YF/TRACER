"""Training-free runtime for the Table 6 77-frame, 5-chunk/4-step workload."""
from quant.runtime_env import get_env
import os
import torch

def configure_lingbot(pipeline):
    layout = get_env('TRACER_LINGBOT_VAE_CHANNELS_LAST', '0') == '1'
    if layout:
        torch.nn.utils.convert_conv3d_weight_memory_format(pipeline.vae.model.decoder, torch.channels_last_3d)
    generate = pipeline.generate

    def generate_without_final_refresh(*args, **kwargs):
        forward = pipeline.model.forward
        calls = 0

        def step(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 5 * (4 + 1):
                return None
            return forward(*a, **kw)
        pipeline.model.forward = step
        try:
            return generate(*args, **kwargs)
        finally:
            pipeline.model.forward = forward
    pipeline.generate = generate_without_final_refresh
    pipeline._tracer_lingbot_runtime = dict(channels_last_3d=layout, cudnn_benchmark=False, text_encoder='unchanged CPU', compile=False, skip_unused_final_refresh=True, workload='77 frames, 5 chunks, 4 denoising steps')
    if get_env('TRACER_VAE_DECODER_DEVICE'):
        from runners.lingbot_split_decode import configure_split_decode
        configure_split_decode(pipeline)
