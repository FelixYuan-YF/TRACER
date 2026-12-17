"""Optional host-staged, stateful Wan decoder on a second CUDA device."""
from quant.runtime_env import get_env
import os
import torch

class StreamingDecoder:

    def __init__(self, vae, device, sync=False):
        self.vae = vae
        self.device = torch.device(device)
        self.sync = sync
        self.stream = torch.cuda.Stream(device=self.device)
        vae.model.decoder.cpu().to(self.device, memory_format=torch.contiguous_format)
        vae.model.conv2.cpu().to(self.device, memory_format=torch.contiguous_format)
        self.scale = [s.cpu().to(self.device) for s in vae.scale]
        self.pending = []
        self.outputs = []

    def submit(self, latent):
        if len(self.pending) == 2:
            (done, source) = self.pending.pop(0)
            done.synchronize()
            del source
        host = latent.detach().cpu().pin_memory()
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(latent.device))
        ready.synchronize()
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            z = host.to(self.device, non_blocking=True).unsqueeze(0)
            with torch.amp.autocast('cuda', dtype=self.vae.dtype):
                z = z / self.scale[1].view(1, -1, 1, 1, 1) + self.scale[0].view(1, -1, 1, 1, 1)
                x = self.vae.model.conv2(z)
                for i in range(x.shape[2]):
                    self.vae.model._conv_idx = [0]
                    frame = self.vae.model.decoder(x[:, :, i:i + 1], feat_cache=self.vae.model._feat_map, feat_idx=self.vae.model._conv_idx)
                    self.outputs.append(frame.float().clamp_(-1, 1).squeeze(0))
            done = torch.cuda.Event()
            done.record(self.stream)
        self.pending.append((done, host))
        if self.sync:
            done.synchronize()

    def finish(self, device):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            video = torch.cat(self.outputs, dim=1)
        self.stream.synchronize()
        host = video.cpu().pin_memory()
        result = host.to(device, non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        return [result]

    def clear(self):
        self.stream.synchronize()
        self.pending.clear()
        self.outputs.clear()
        self.vae.model.clear_cache()

def configure_split_decode(pipeline):
    device = get_env('TRACER_VAE_DECODER_DEVICE')
    device = 'cuda:' + device if device.isdigit() else device
    if get_env('TRACER_VAE_DECODER_DEVICES'):
        from runners.lingbot_width_streaming import WidthStreamingDecoder
        decoder = WidthStreamingDecoder(pipeline.vae, ['cuda:' + v for v in get_env('TRACER_VAE_DECODER_DEVICES').split(',')], get_env('TRACER_VAE_DECODE_SYNC', '0') == '1')
    else:
        decoder = StreamingDecoder(pipeline.vae, device, get_env('TRACER_VAE_DECODE_SYNC', '0') == '1')
    generate = pipeline.generate

    def streaming_generate(*args, **kwargs):
        convert = pipeline._convert_flow_pred_to_x0
        forward = pipeline.model.forward
        decode = pipeline.vae.decode
        conversions = 0
        waiting = None
        calls = 0

        def converted(*a, **kw):
            nonlocal conversions, waiting
            result = convert(*a, **kw)
            conversions += 1
            if conversions % 4 == 0:
                if decoder.sync:
                    waiting = result
                else:
                    decoder.submit(result)
            return result

        def refreshed(*a, **kw):
            nonlocal waiting, calls
            calls += 1
            result = forward(*a, **kw)
            if calls % 5 == 0 and waiting is not None:
                decoder.submit(waiting)
                waiting = None
            return result

        def finish(zs):
            nonlocal waiting
            if waiting is not None:
                decoder.submit(waiting)
                waiting = None
            return decoder.finish(zs[0].device)
        pipeline._convert_flow_pred_to_x0 = converted
        pipeline.model.forward = refreshed
        pipeline.vae.decode = finish
        try:
            return generate(*args, **kwargs)
        finally:
            pipeline._convert_flow_pred_to_x0 = convert
            pipeline.model.forward = forward
            pipeline.vae.decode = decode
            decoder.clear()
    pipeline.generate = streaming_generate
    pipeline._tracer_split_decoder = decoder
    pipeline._tracer_lingbot_runtime.update(decoder_device=str(decoder.device), decode_sync=decoder.sync, transfer='pinned host; no P2P', max_pending=2)
