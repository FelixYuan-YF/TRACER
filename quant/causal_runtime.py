"""Host-side bookkeeping for the single-device LingBot causal-fast runner."""
from quant.runtime_env import get_env


def enabled(name):
    return get_env(name, '1') != '0'


def cache_refresh_required(start, end, next_end, window, sink):
    """Whether a finalized chunk intersects the next chunk's attention history.

    Coordinates are latent frames; None means no following chunk. Full-history
    attention always needs intermediate refreshes. The caller must retain the
    legacy path for model hooks with other observable cache-call side effects.
    """
    if next_end is None:
        return False
    if window < 0:
        return True
    recent_start = max(sink, next_end - (window - sink))
    return start < min(end, sink) or max(start, recent_start) < end


def cache_indices(cache):
    host = cache.get('_host_indices')
    if host is not None:
        return host
    return (int(cache['global_end_index'].item()), int(cache['local_end_index'].item()))


def update_cache_indices(cache, global_end, local_end):
    old = cache.get('_host_indices')
    if old is None or old[0] != global_end:
        cache['global_end_index'].fill_(global_end)
    if old is None or old[1] != local_end:
        cache['local_end_index'].fill_(local_end)
    if old is not None:
        cache['_host_indices'] = (global_end, local_end)


def optimization_settings():
    return {name: enabled(name) for name in (
        'TRACER_HOST_KV_INDICES', 'TRACER_SKIP_UNUSED_KV_REFRESH',
        'TRACER_FUSE_CORRECTION')}
