"""Width parallel Wan VAE with intact global middle attention and temporal caches."""
import torch
import torch.distributed as dist

def gather_width(x):
    n = dist.get_world_size()
    shape = torch.tensor(x.shape, device=x.device)
    shapes = [torch.empty_like(shape) for _ in range(n)]
    dist.all_gather(shapes, shape)
    widths = [int(s[-1]) for s in shapes]
    maximum = max(widths)
    pad = torch.nn.functional.pad(x, (0, maximum - x.shape[-1])).contiguous()
    parts = [torch.empty_like(pad) for _ in range(n)]
    dist.all_gather(parts, pad)
    return torch.cat([v[..., :w] for (v, w) in zip(parts, widths)], dim=-1)

def configure_spatial_vae(pipeline, halo=16, decode_enabled=True):
    vae = pipeline.vae
    rank = dist.get_rank()
    size = dist.get_world_size()
    bounds = [104 * i // size for i in range(size + 1)]
    (left, right) = bounds[rank:rank + 2]
    start = max(0, left - halo)
    end = min(104, right + halo)
    encode = vae.encode

    def encoded(videos):
        result = encode([v[..., start * 8:end * 8].contiguous() for v in videos])
        return [gather_width(v[..., left - start:right - start]) for v in result]
    attention = vae.model.encoder.middle[1]
    forward = attention.forward

    def global_attention(x):
        full = gather_width(x[..., left - start:right - start])
        return forward(full)[..., start:end].contiguous()
    attention.forward = global_attention
    vae.encode = encoded
    if not decode_enabled:
        return
    decoder = vae.model.decoder
    enter = decoder.upsamples[0].register_forward_pre_hook(lambda module, args: (args[0][..., start:end].contiguous(), *args[1:]))
    decode = vae.decode

    def decoded(zs):
        result = decode(zs)
        return [gather_width(v[..., (left - start) * 8:(right - start) * 8]) for v in result]
    vae.decode = decoded
    pipeline._tracer_lingbot_runtime.update(vae_width_parallel=size, halo_latent_columns=halo, vae_global_attention=True)
