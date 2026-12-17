"""Ordering, adapter calls and failure cleanup for both current LingBot loops."""
from types import SimpleNamespace
import pytest
import runners.lingbot_split_decode as split


@pytest.mark.parametrize('sync', [False, True])
@pytest.mark.parametrize('official', [False, True])
def test_order_and_adapter_activity(monkeypatch, sync, official):
    events = []
    class Decoder:
        def __init__(self, *a): self.sync=sync; self.device='cuda:1'
        def submit(self, x): events.append(('decode',x))
        def finish(self, device): return ['video']
        def clear(self): events.append(('clear',))
    monkeypatch.setattr(split, 'StreamingDecoder', Decoder)
    monkeypatch.setenv('TRACER_VAE_DECODER_DEVICE','1')
    pipe=SimpleNamespace(_tracer_lingbot_runtime={}, vae=SimpleNamespace(decode=lambda zs: None))
    def forward(x, phase): events.append((phase,x))
    pipe.model=SimpleNamespace(forward=forward)
    pipe._convert_flow_pred_to_x0=lambda x:x
    def generate(fail=False):
        for chunk in range(5):
            for step in range(4):
                pipe.model.forward(chunk,'adapter_denoise')
                pipe._convert_flow_pred_to_x0(chunk)
            if chunk<4 or official:pipe.model.forward(chunk,'adapter_refresh')
            if fail:raise RuntimeError('denoiser failed')
        return pipe.vae.decode([SimpleNamespace(device='cuda:0')])
    pipe.generate=generate
    split.configure_split_decode(pipe)
    assert pipe.generate()==['video']
    for chunk in range(4):
        d=events.index(('decode',chunk));r=events.index(('adapter_refresh',chunk))
        assert (d>r)==sync
    assert sum(e[0]=='adapter_denoise' for e in events)==20
    assert sum(e[0]=='adapter_refresh' for e in events)==(5 if official else 4)
    assert [e[1] for e in events if e[0]=='decode']==list(range(5))
    convert=pipe._convert_flow_pred_to_x0;forward=pipe.model.forward;decode=pipe.vae.decode
    with pytest.raises(RuntimeError,match='denoiser failed'):pipe.generate(fail=True)
    assert events[-1]==('clear',)
    assert pipe._convert_flow_pred_to_x0 is convert
    assert pipe.model.forward is forward
    assert pipe.vae.decode is decode




def test_unset_device_preserves_single_gpu_runtime(monkeypatch):
    from runners.lingbot_runtime import configure_lingbot
    monkeypatch.delenv('TRACER_VAE_DECODER_DEVICE',raising=False)
    monkeypatch.delenv('TRACER_LINGBOT_VAE_CHANNELS_LAST',raising=False)
    calls=[]
    forward=lambda: calls.append('forward')
    pipe=SimpleNamespace(model=SimpleNamespace(forward=forward))
    def generate():
        for _ in range(25):pipe.model.forward()
        return 'single gpu video'
    pipe.generate=generate
    configure_lingbot(pipe)
    assert pipe.generate()=='single gpu video'
    assert len(calls)==24
    assert pipe.model.forward is forward
    assert not hasattr(pipe,'_tracer_split_decoder')
