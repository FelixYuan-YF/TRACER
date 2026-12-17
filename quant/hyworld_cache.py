"""Prepare HY context refreshes without reusing stale pose-relative keys."""


def prepare_context_cache(layers, selected_frames, quant_config):
    compressed = quant_config is not None and getattr(quant_config, 'quant_type', 'none') != 'none'
    if compressed:
        # The legacy incremental compression policy is indexed by absolute
        # chunk position. A moving selection requires a different policy.
        if selected_frames != list(range(len(selected_frames))):
            raise ValueError('HY compressed KV currently requires contiguous full history; bounded pose-selected memory supports uncompressed KV only')
        return
    # Official HY replaces the entire recomputed context. Pose-relative keys
    # and deeper-layer hidden states can change even when an old prefix stays.
    # Clear storage too, so evicted frames do not continue consuming memory.
    for layer in layers:
        layer['k'].clear()
        layer['v'].clear()
        layer['end_index'] = 0
