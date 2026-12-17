"""Ulysses full-history attention, including unequal head splits for CP3."""
import types
import torch
import torch.distributed as dist

def exchange(x, reverse=False, heads=None):
    rank = dist.get_rank()
    size = dist.get_world_size()
    if not reverse:
        (b, s, h, d) = x.shape
        counts = [h // size + (i < h % size) for i in range(size)]
        chunks = x.split(counts, dim=2)
        send = torch.cat([c.contiguous().flatten() for c in chunks])
        receive = x.new_empty(b * s * counts[rank] * d * size)
        dist.all_to_all_single(receive, send, output_split_sizes=[b * s * counts[rank] * d] * size, input_split_sizes=[b * s * v * d for v in counts])
        return torch.cat([v.view(b, s, counts[rank], d) for v in receive.chunk(size)], dim=1)
    (b, full, h, d) = x.shape
    s = full // size
    counts = [heads // size + (i < heads % size) for i in range(size)]
    send = torch.cat([v.contiguous().flatten() for v in x.chunk(size, dim=1)])
    receive = x.new_empty(b * s * heads * d)
    splits = [b * s * v * d for v in counts]
    dist.all_to_all_single(receive, send, output_split_sizes=splits, input_split_sizes=[b * s * h * d] * size)
    return torch.cat([v.view(b, s, c, d) for (v, c) in zip(receive.split(splits), counts)], dim=2)

def configure_context_parallel(pipeline):
    from wan.distributed.sequence_parallel import sp_dit_forward_causal, causal_rope_apply
    from wan.modules.attention import flash_attention
    rank = dist.get_rank()
    size = dist.get_world_size()
    pipeline.sp_size = size
    native_forward = types.MethodType(sp_dit_forward_causal, pipeline.model)
    caches = {}

    def forward(*a, **kw):
        if not caches:
            pipeline._tracer_lingbot_runtime['full_history_kv_bytes_per_rank'] = sum((v.numel() * v.element_size() for cache in kw['kv_cache'] for (k, v) in cache.items() if k in ('k', 'v')))
        caches['self'] = kw['kv_cache']
        caches['cross'] = kw['crossattn_cache']
        return native_forward(*a, **kw)
    pipeline.model.forward = forward
    decode = pipeline.vae.decode

    def release_then_decode(zs):
        for group in caches.values():
            for cache in group:
                cache.pop('k', None)
                cache.pop('v', None)
        caches.clear()
        return decode(zs)
    pipeline.vae.decode = release_then_decode
    generate = pipeline.generate

    def generated(*a, **kw):
        try:
            return generate(*a, **kw)
        finally:
            caches.clear()
    pipeline.generate = generated
    initialize = pipeline._initialize_self_kv_cache

    def allocate(*a, **kw):
        shape = list(kw['shape'])
        heads = pipeline.model.num_heads
        shape[2] = heads // size + (rank < heads % size)
        kw['shape'] = shape
        return initialize(*a, **kw)
    pipeline._initialize_self_kv_cache = allocate

    def attention(self, x, seq_lens, grid_sizes, freqs, kv_cache=None, current_start=0, max_attention_size=1000000, frame_seqlen=None, seq_lens_int=None):
        (b, s, _) = x.shape
        n = self.num_heads
        d = self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        dtypes = (q.dtype, k.dtype, v.dtype)
        (q, k, v) = [z.to(dtype) for (z, dtype) in zip(exchange(torch.cat((q, k, v), dim=0)).chunk(3, dim=0), dtypes)]
        valid = int(seq_lens) if seq_lens_int is None else seq_lens_int
        frame = int(grid_sizes[0, 1] * grid_sizes[0, 2]) if frame_seqlen is None else frame_seqlen
        q = causal_rope_apply(q, grid_sizes, freqs, current_start // frame).type_as(v)[:, :valid]
        k = causal_rope_apply(k, grid_sizes, freqs, current_start // frame).type_as(v)[:, :valid]
        end = current_start + valid
        kv_cache['k'][:, current_start:end] = k
        kv_cache['v'][:, current_start:end] = v[:, :valid]
        out = flash_attention(q, kv_cache['k'][:, :end], kv_cache['v'][:, :end])
        kv_cache['global_end_index'].fill_(end)
        kv_cache['local_end_index'].fill_(end)
        if out.shape[1] < s * size:
            out = torch.cat([out, out.new_zeros(b, s * size - valid, out.shape[2], d)], dim=1)
        return self.o(exchange(out, True, n).flatten(2))
    for block in pipeline.model.blocks:
        block.self_attn.forward = types.MethodType(attention, block.self_attn)
    pipeline._tracer_lingbot_runtime.update(context_parallel=size, heads_per_rank=[pipeline.model.num_heads // size + (i < pipeline.model.num_heads % size) for i in range(size)], kv='full-history BF16 sharded by heads')
