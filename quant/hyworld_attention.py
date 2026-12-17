"""Explicit self-attention backend for bundled HYWorld integer inference only."""
import torch.nn.functional as F


def attention(query, key, value, backend):
    """Consume ephemeral concatenated Q/K/V; upstream Sage smooths K in-place."""
    if backend == 'sageattn':
        from sageattention import sageattn
        # Match the pinned official RoPE/ProPE call, including layout and mask.
        return sageattn(query, key, value, tensor_layout='HND', is_causal=False)
    if backend == 'sdpa':
        return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
    raise ValueError(f'Unsupported HYWorld self-attention backend: {backend}')


def configure(model, backend):
    if backend not in ('sageattn', 'sdpa'):
        raise ValueError(f'Unsupported HYWorld self-attention backend: {backend}')
    if backend == 'sageattn':
        from sageattention import sageattn  # Fail explicitly, never silently fall back.
    processors = [block.attn1.processor for block in model.blocks]
    if not processors or any(type(p).__name__ != 'CausalCameraPRopeWanAttnProcessor2_0'
                             for p in processors):
        raise ValueError('Expected HYWorld camera-conditioned self-attention processors')
    for processor in processors:
        processor._tracer_backend = backend
    model._tracer_self_attention_backend = backend
    return len(processors)


def add_option(parser):
    parser.add_argument('--hyworld-attention-backend', choices=('sageattn', 'sdpa'),
                        default='sageattn', help='Bundled integer inference self-attention; '
                        'official BF16 always retains its upstream SageAttention call.')
