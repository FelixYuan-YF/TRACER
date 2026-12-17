"""Two-GPU stateful Wan decoder; generation retains the upstream full history."""
import types
import numpy as np
import torch

def install(runner, synchronous=False, decoder_device=1):
    pipe = runner.pipe
    device = torch.device('cuda', decoder_device)
    generator_device = next(pipe.transformer.parameters()).device.index
    if decoder_device == generator_device:
        raise ValueError('Split decoding needs a different CUDA device')
    vae = pipe.dist_vae.pipe
    vae.decoder.cpu().to(device)
    vae.post_quant_conv.cpu().to(device)
    stream = torch.cuda.Stream(device=device)
    (pending, outputs, sources) = ([], [], [])
    predict = runner.predict

    def decode_next(self, output_type='np'):
        state = self._decode_state
        (idx, chunk) = (state['current_latent_idx'], state['chunk_i'])
        if idx >= state['total_latents']:
            return None
        if len(pending) == 8:
            pending.pop(0).synchronize()
            sources.pop(0)
        latent = state['all_latents'][:, :, idx:idx + 1].to(vae.dtype)
        latent = latent / state['latents_std'].to(latent.dtype) + state['latents_mean'].to(latent.dtype)
        ready = torch.cuda.Event()
        ready.record()
        host_latent = latent.cpu().pin_memory()
        with torch.cuda.device(device), torch.cuda.stream(stream):
            stream.wait_event(ready)
            copied = host_latent.to(device, non_blocking=True)
            value = vae.decode(copied, return_dict=False, is_first_chunk=idx == 0 and chunk == 0)[0]
            done = torch.cuda.Event()
            done.record()
        sources.append(host_latent)
        pending.append(done)
        if not synchronous:
            outputs.append(value)
        if synchronous:
            done.synchronize()
        state['current_latent_idx'] += 1
        if synchronous:
            return pipe.video_processor.postprocess_video(value, output_type=output_type)
        return np.empty((1, 0, value.shape[3], value.shape[4], 3), dtype=np.float32)

    def predict_split(*args, **kwargs):
        pending.clear()
        outputs.clear()
        sources.clear()
        try:
            result = predict(*args, **kwargs)
            stream.synchronize()
            if synchronous:
                return result
            result['video'] = np.concatenate([pipe.video_processor.postprocess_video(v, output_type='np') for v in outputs], axis=1)
            return result
        finally:
            stream.synchronize()
            pending.clear()
            outputs.clear()
            sources.clear()
    pipe.decode_next_latent = types.MethodType(decode_next, pipe)
    runner.predict = predict_split
    settings = {'generator_device': generator_device, 'decoder_device': decoder_device, 'synchronous': synchronous, 'peer_access': torch.cuda.can_device_access_peer(generator_device, decoder_device), 'transfer_route': 'explicit pinned host'}
    pipe._tracer_split_decode = settings
    return settings
