"""Read-only residency snapshots, collected outside the timed generation."""
import torch


def tensor_storage(tensors):
    seen, sizes = set(), {}
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            sizes[key[0]] = sizes.get(key[0], 0) + storage.nbytes()
    return sizes


def snapshot(pipe):
    modules = {}
    for name in ('text_encoder', 'transformer', 'transformer_2', 'vae'):
        module = getattr(pipe, name, None)
        if isinstance(module, torch.nn.Module):
            modules[name] = tensor_storage([*module.parameters(), *module.buffers()])
    tensors, layers = [], []
    for layer in getattr(pipe, '_kv_cache', []):
        row = {}
        for name in ('k', 'v'):
            value = layer.get(name)
            if isinstance(value, torch.Tensor):
                tensors.append(value)
                row[name] = dict(shape=list(value.shape), dtype=str(value.dtype))
            elif hasattr(value, 'chunks'):
                chunks = [x for x in value.chunks if isinstance(x, torch.Tensor)]
                if value.quantized_spans:
                    raise ValueError('This raw-KV diagnostic requires uncompressed cache')
                tensors.extend(chunks)
                row[name] = dict(capacity_frames=len(value.chunks), resident_frames=len(chunks),
                                 dtype=str(value.dtype), end_index=layer.get('end_index'))
        layers.append(row)
    return dict(component_storage_bytes=modules, kv_storage_bytes=tensor_storage(tensors),
                kv_layers=layers, note='Snapshot after generation, not a peak breakdown; '
                'component and KV storage counted separately, excluding temporary activations.')
