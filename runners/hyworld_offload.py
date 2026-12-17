"""Text-encoder placement only; retain each backend's encode_prompt computation."""
from quant.runtime_env import get_env
from functools import wraps
import inspect
import os
import time
import torch

def add_text_encoder_offload_option(parser):
    import argparse
    parser.add_argument('--offload-text-encoder', action=argparse.BooleanOptionalAction, default=True, help='Keep T5 on CPU between requests, encode prompts on GPU, then offload before denoising. Same policy for official BF16 and quantized runners; transfers are included in end-to-end timing. Disable to retain T5 on GPU.')

def install_text_encoder_offload(pipe, device):
    """Transfer around the original prompt encoder, including exceptional exits."""
    if getattr(pipe, '_tracer_text_encoder_offload', False):
        raise ValueError('Text encoder offload already installed')
    device = torch.device(device)
    original = pipe.encode_prompt
    signature = inspect.signature(original)
    retain_cpu = get_env('TRACER_RETAIN_T5_CPU_WEIGHTS', '1') == '1'
    pipe.text_encoder.to('cpu')
    pin_cpu = retain_cpu and device.type == 'cuda' and (get_env('TRACER_PIN_T5_CPU_WEIGHTS', '1') == '1')
    pin_start = time.perf_counter()
    if pin_cpu:
        for parameter in pipe.text_encoder.parameters():
            parameter.data = parameter.data.pin_memory()
        for module in pipe.text_encoder.modules():
            for (name, value) in module._buffers.items():
                if value is not None:
                    module._buffers[name] = value.pin_memory()
    pipe._tracer_pin_setup_seconds = time.perf_counter() - pin_start
    cpu_parameters = [(p, p.detach()) for p in pipe.text_encoder.parameters()] if retain_cpu else []
    cpu_buffers = [(m, name, value) for m in pipe.text_encoder.modules() for (name, value) in m._buffers.items() if value is not None] if retain_cpu else []
    original_class = type(pipe)
    pipe.__class__ = type(original_class.__name__ + 'TextEncoderOffload', (original_class,), {'device': property(lambda self: device), '_execution_device': property(lambda self: device)})

    @wraps(original)
    def encode_prompt(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        target = bound.arguments.get('device') or device
        if torch.device(target) != device:
            raise ValueError('Prompt encoding must use the pipeline execution device')
        if 'offload_text_encoder' in signature.parameters:
            bound.arguments['offload_text_encoder'] = False
        try:
            if pin_cpu:
                pipe.text_encoder.to(device, non_blocking=True)
            else:
                pipe.text_encoder.to(device)
            return original(*bound.args, **bound.kwargs)
        finally:
            if retain_cpu:
                for (parameter, value) in cpu_parameters:
                    parameter.data = value
                for (module, name, value) in cpu_buffers:
                    module._buffers[name] = value
            else:
                pipe.text_encoder.to('cpu')
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    pipe.encode_prompt = encode_prompt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    pipe._tracer_text_encoder_offload = True
    pipe._tracer_text_encoder_offload_settings = dict(retain_cpu_weights=retain_cpu, pin_cpu_weights=pin_cpu, pin_setup_seconds=pipe._tracer_pin_setup_seconds)
