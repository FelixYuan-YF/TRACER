"""GPU UMT5 overlaps VAE encoding; embeddings resolve before the first DiT call."""
import torch
import torch.distributed as dist

def configure_gpu_text(pipeline, device='cuda:0', offload=False):
    encoder = pipeline.text_encoder
    rank = dist.get_rank()
    if rank == 0:
        encoder.model.to(device)
    compute = torch.cuda.Stream(device=device) if rank == 0 else None
    transfer = torch.cuda.Stream(device=pipeline.device) if rank == 0 else None
    state = {}
    base = encoder.__class__
    forward = pipeline.model.forward

    class GPUText(base):

        def __call__(self, texts, requested_device):
            (ids, mask) = self.tokenizer(texts, return_mask=True, add_special_tokens=True)
            lengths = mask.gt(0).sum(dim=1).tolist()
            context = torch.empty(lengths[0], 4096, dtype=self.dtype, device=pipeline.device)
            if rank == 0:
                if offload:
                    self.model.to(device)
                with torch.cuda.device(device), torch.cuda.stream(compute):
                    value = self.model(ids.to(device), mask.to(device))[0, :lengths[0]]
                    host = torch.empty_like(value, device='cpu', pin_memory=True)
                    host.copy_(value, non_blocking=True)
                    copied = torch.cuda.Event()
                    copied.record(compute)
                with torch.cuda.device(pipeline.device), torch.cuda.stream(transfer):
                    transfer.wait_event(copied)
                    context.copy_(host, non_blocking=True)
                    ready = torch.cuda.Event()
                    ready.record(transfer)
                state.update(ready=ready, host=host, value=value)
            state['context'] = context
            state['pending'] = True
            return [context]

    def resolved(*a, **kw):
        if state.get('pending'):
            if rank == 0:
                torch.cuda.current_stream(pipeline.device).wait_event(state['ready'])
                if offload:
                    state['ready'].synchronize()
                    encoder.model.cpu()
                    torch.cuda.empty_cache()
            dist.broadcast(state['context'], 0)
            state.clear()
        return forward(*a, **kw)
    encoder.__class__ = GPUText
    pipeline.model.forward = resolved
    pipeline._tracer_lingbot_runtime.update(text_encoder='rank0 GPU ' + str(device), text_offload=offload, text_overlap='GPU streams; broadcast resolved after VAE encode')
