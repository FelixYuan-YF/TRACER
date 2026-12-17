"""Inference-only MG2 cache scheduling around the unmodified official runtime.

Upstream visual/mouse/keyboard writers use metadata only through item()/fill_().
Keeping those scalar tensors on CPU removes their CUDA synchronization without
changing any K/V storage, eviction, attention, or action computations.
"""
from contextlib import contextmanager
from functools import wraps
import torch
from quant.causal_runtime import enabled


@contextmanager
def optimize_cache_runtime(pipeline, *, num_chunks, active):
    if not active:
        yield
        return
    patches=[]
    def patch(obj,name,value):
        # Restore absence as well as value; Module.forward normally lives on
        # the class, while initialized cache helpers can be instance methods.
        own=name in obj.__dict__
        old=getattr(obj,name)
        patches.append((obj,name,old,own))
        setattr(obj,name,value)
    if enabled('TRACER_HOST_KV_INDICES'):
        for method,attributes in [('_initialize_kv_cache',('kv_cache1',)),
                                  ('_initialize_kv_cache_mouse_and_keyboard',('kv_cache_mouse','kv_cache_keyboard'))]:
            original=getattr(pipeline,method)
            def initialize(*args,_original=original,_attributes=attributes,**kwargs):
                result=_original(*args,**kwargs)
                for attr in _attributes:
                    for cache in getattr(pipeline,attr):
                        for key in ('global_end_index','local_end_index'):
                            # These official initializers always initialize at 0.
                            cache[key]=torch.zeros(1,dtype=torch.long,device='cpu')
                return result
            patch(pipeline,method,initialize)
    generator=pipeline.generator
    if enabled('TRACER_SKIP_UNUSED_KV_REFRESH') and not hasattr(generator.model,'_dvdquant_runtime'):
        original=generator.forward
        total=num_chunks*(len(pipeline.denoising_step_list)+1)
        calls=0
        @wraps(original)
        def forward(*args,**kwargs):
            nonlocal calls
            calls+=1
            # Only the final clean-context call has no future consumer.
            # Intermediate visual AND action histories are all retained.
            if calls==total and kwargs.get('current_start')==(num_chunks-1)*pipeline.num_frame_per_block*pipeline.frame_seq_length:
                return None,None
            return original(*args,**kwargs)
        patch(generator,'forward',forward)
    try:
        yield
    finally:
        for obj,name,old,own in reversed(patches):
            if own: setattr(obj,name,old)
            else: delattr(obj,name)
