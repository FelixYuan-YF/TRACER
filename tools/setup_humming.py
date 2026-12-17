"""Create a pinned, isolated Humming source install for the W3/W4 INT8 backend.

No PyTorch upgrade and no global torch dtype monkeypatch. Set TRACER_HUMMING_ROOT
in inference processes to the returned directory. CUDA/JIT caches belong on data storage.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

PIN = "befaa441f339300dab91f8caa469d516f63b8c86"


def install(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise ValueError(f"Expected Humming {PIN}, got {revision}")
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Humming source must be clean")
    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source / "humming", target / "humming", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(source / "LICENSE", target / "LICENSE")
    dtype_file = target / "humming/dtypes.py"
    code = dtype_file.read_text()
    old = "    float8e8m0: torch.float8_e8m0fnu,\n"
    assert code.count(old) == 1
    code = code.replace(old, "")
    code += '\nif hasattr(torch, "float8_e8m0fnu"):\n    torch_dtype_map[float8e8m0] = torch.float8_e8m0fnu\n'
    dtype_file.write_text(code)
    import torch
    if not hasattr(torch, "float8_e8m0fnu"):
        for name, line in (
            ("utils.h", "    case 20080800: return ScalarType::Float8_e8m0fnu;"),
            ("tma.h", "    case ScalarType::Float8_e8m0fnu: return CU_TENSOR_MAP_DATA_TYPE_UINT8;"),
        ):
            path = target / "humming/csrc/launcher" / name
            text = path.read_text()
            assert text.count(line) == 1
            path.write_text(text.replace(line, "    // E8M0 unavailable in this PyTorch build."))
    patch = Path(__file__).resolve().parents[1] / "quant/kernels/humming/fp32-channel-scale.patch"
    subprocess.run(["patch", "--batch", "-p1", "-i", str(patch)], cwd=target, check=True)
    manifest = {"repository": "https://github.com/vllm-project/humming", "commit": PIN,
                "patches": ["Register optional E8M0 dtype only when available; omit unavailable C++ enum cases"],
                "epilogue_patch": "fp32-channel-scale.patch",
                "scope": "INT8 compute with FP32 scales; E8M0 unavailable on torch 2.5"}
    (target / "tracer-install.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    install(args.source, args.target)
