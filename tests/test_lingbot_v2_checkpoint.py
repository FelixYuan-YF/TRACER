"""Check LingBot 1.3B and 14B checkpoint layouts and model identity offline."""
import json
import struct
import sys
from types import SimpleNamespace

import pytest
import torch

from runners.lingbot_v2_checkpoint import (
    configure_lingbot_checkpoint, infer_small_config, lingbot_identity,
    load_small_model, read_shard_layout, small_checkpoint_loader,
    validate_lingbot_identity,
)


def shapes_1_3b():
    # Dimensions verified from the six official safetensors headers. No weights.
    shapes = {
        "patch_embedding.weight": (1536, 36, 1, 2, 2),
        "head.head.weight": (64, 1536),
        "text_embedding.0.weight": (1536, 4096),
        "time_embedding.0.weight": (1536, 256),
    }
    shapes.update({f"blocks.{i}.ffn.0.weight": (8960, 1536) for i in range(30)})
    return shapes


def write_headers(root, shapes):
    names = list(shapes)
    weight_map = {}
    for i, group in enumerate((names[::2], names[1::2])):
        name = f"model-{i:05d}.safetensors"
        header = {k: {"shape": shapes[k], "dtype": "F32", "data_offsets": [0, 0]} for k in group}
        content = json.dumps(header).encode()
        (root / name).write_bytes(struct.pack("<Q", len(content)) + content)
        weight_map.update({k: name for k in group})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def small_args(tmp_path):
    return SimpleNamespace(model_variant="lingbot_v2", infer_mode="causal_fast",
                           lingbot_model_size="1.3b", lingbot_num_heads=None,
                           checkpoint_dir=str(tmp_path), shared_checkpoint_dir=None)


def test_header_config_and_shared_assets(tmp_path):
    shapes = shapes_1_3b()
    write_headers(tmp_path, shapes)
    shards, loaded = read_shard_layout(tmp_path)
    assert len(shards) == 2 and shapes == loaded
    cfg = infer_small_config(loaded)
    assert (cfg["dim"], cfg["num_layers"], cfg["num_heads"], cfg["ffn_dim"]) == (1536, 30, 12, 8960)
    shared = tmp_path / "shared"
    shared.mkdir()
    for name in ("t5.pth", "vae.pth", "tokenizer"):
        (shared / name).touch()
    args = small_args(tmp_path)
    args.shared_checkpoint_dir = str(shared)
    pipeline_cfg = SimpleNamespace(t5_checkpoint="t5.pth", vae_checkpoint="vae.pth", t5_tokenizer="tokenizer", dim=5120)
    layout = configure_lingbot_checkpoint(args, pipeline_cfg)
    assert layout[2] == cfg and pipeline_cfg.dim == 1536
    assert pipeline_cfg.vae_checkpoint == str(shared / "vae.pth")
    assert pipeline_cfg.num_heads == 12


def test_invalid_model_heads_and_missing_assets(tmp_path):
    with pytest.raises(ValueError, match="heads"):
        infer_small_config(shapes_1_3b(), 0)
    wrong = shapes_1_3b()
    wrong["patch_embedding.weight"] = (5120, 36, 1, 2, 2)
    with pytest.raises(ValueError, match="architecture"):
        infer_small_config(wrong)
    args = small_args(tmp_path)
    with pytest.raises(ValueError, match="shared-checkpoint-dir"):
        configure_lingbot_checkpoint(args, None)
    args.infer_mode = "causal_pretrain"
    with pytest.raises(ValueError, match="causal_fast"):
        configure_lingbot_checkpoint(args, None)


def test_legacy_artifacts_only_allowed_for_14b(tmp_path):
    args = small_args(tmp_path)
    with pytest.raises(ValueError, match="model_size mismatch"):
        validate_lingbot_identity({}, args)
    validate_lingbot_identity(lingbot_identity(args), args)
    payload = lingbot_identity(args)
    args.lingbot_num_heads = 6
    with pytest.raises(ValueError, match="num_heads mismatch"):
        validate_lingbot_identity(payload, args)
    validate_lingbot_identity({}, SimpleNamespace())


def test_shard_loader_materializes_bf16_and_keeps_complex_rope(tmp_path):
    pytest.importorskip("accelerate")
    safe = pytest.importorskip("safetensors.torch")

    class Tiny(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.q = torch.nn.Linear(4, 4)
            self.v = torch.nn.Linear(4, 4)
            self.freqs = torch.polar(torch.ones(3, 2), torch.ones(3, 2))

    reference = Tiny()
    state = reference.state_dict()
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    shards = []
    for layer in ("q", "v"):
        path = tmp_path / f"{layer}.safetensors"
        safe.save_file({k: v for k, v in state.items() if k.startswith(layer)}, str(path))
        shards.append(path)
    model = load_small_model(Tiny, (shards, shapes, {}), dtype=torch.bfloat16, local_attn_size=-1, sink_size=0)
    for key, value in model.state_dict().items():
        assert not value.is_meta and value.dtype == torch.bfloat16
        torch.testing.assert_close(value, state[key].bfloat16())
    torch.testing.assert_close(model.freqs, reference.freqs)
    assert not model.training
    shapes.pop("q.weight")
    with pytest.raises(ValueError, match="state dict differs"):
        load_small_model(Tiny, (shards, shapes, {}), dtype=torch.bfloat16, local_attn_size=-1, sink_size=0)


def test_constructor_hook_is_scoped(monkeypatch):
    module = sys.modules[__name__]
    marker = object()
    monkeypatch.setattr(module, "WanModelFast", marker, raising=False)
    class Pipeline:
        pass
    wan = SimpleNamespace(WanI2VCausal=Pipeline)
    with pytest.raises(RuntimeError):
        with small_checkpoint_loader(wan, ([], {}, {})):
            assert module.WanModelFast is not marker
            raise RuntimeError("constructor error")
    assert module.WanModelFast is marker
    with small_checkpoint_loader(wan, None):
        assert module.WanModelFast is marker


def test_14b_root_shards_without_diffusers_config(tmp_path):
    root=tmp_path/'transformers';root.mkdir()
    shapes={'patch_embedding.weight':(5120,36,1,2,2),'head.head.weight':(64,5120),
            'text_embedding.0.weight':(5120,4096),'time_embedding.0.weight':(5120,256)}
    shapes.update({f'blocks.{i}.ffn.0.weight':(13824,5120) for i in range(40)})
    write_headers(root,shapes)
    (root/'model.safetensors.index.json').rename(root/'diffusion_pytorch_model.safetensors.index.json')
    args=SimpleNamespace(lingbot_model_size='14b',lingbot_num_heads=None,checkpoint_dir=str(tmp_path))
    cfg=SimpleNamespace(fast_checkpoint='transformers',sample_shift=10.)
    shards,loaded,config=configure_lingbot_checkpoint(args,cfg)
    assert loaded==shapes and len(shards)==2
    assert (cfg.dim,cfg.num_heads,cfg.num_layers,cfg.ffn_dim)==(5120,40,40,13824)
    assert cfg.sample_shift==10.
