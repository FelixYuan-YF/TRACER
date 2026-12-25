<h1 align="center">TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models</h1>

<div align="center">
  <a href="https://felixyuan-yf.github.io/">Yufeng Yuan</a><sup>1,3,*</sup> &ensp;
  <a href="https://list0830.github.io/">Shuaiting Li</a><sup>2,3,*</sup> &ensp;
  <a href="https://oiiiwjh.github.io/">Jiahao Wang</a><sup>1,3</sup> &ensp;
  <a href="https://jingyechen.github.io/">Jingye Chen</a><sup>3</sup>
</div>
<div align="center">
  <a href="https://github.com/qiuyu96">Qiuyu Wang</a><sup>3</sup> &ensp;
  <a href="https://ken-ouyang.github.io/">Hao Ouyang</a><sup>3</sup> &ensp;
  <a href="https://shenyujun.github.io/">Yujun Shen</a><sup>3</sup> &ensp;
  <a href="https://person.zju.edu.cn/en/7fj86kj">Haibin Shen</a><sup>2</sup> &ensp;
  <a href="https://yoyo000.github.io/">Yao Yao</a><sup>1,†</sup>
</div>
<div align="center">
  <sup>1</sup>Nanjing University &ensp;
  <sup>2</sup>Zhejiang University &ensp;
  <sup>3</sup>Ant Group
</div>
<div align="center">
  <sup>*</sup>Equal Contribution &ensp; <sup>†</sup>Corresponding Author
</div>

<br>

<p align="center">
  <a href="https://robbyant-research.github.io/TRACER/"><img src="https://img.shields.io/static/v1?label=Project&amp;message=Website&amp;color=8A2BE2" alt="Project: Website"></a>
  <a href="https://arxiv.org/abs/2612.35525"><img src="https://img.shields.io/static/v1?label=Paper&amp;message=arXiv&amp;color=red&amp;logo=arxiv" alt="Paper: arXiv"></a>
  <a href="https://huggingface.co/Robbyant-Research/TRACER"><img src="https://img.shields.io/static/v1?label=Checkpoints&amp;message=Hugging%20Face&amp;color=yellow&amp;logo=huggingface" alt="Checkpoints: Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="TRACER preserves visual detail over a causal rollout compared with the quantized baseline; teaser from the paper.">
</p>

## Overview

**TRACER** improves quantized causal world models with compact, low-rank
corrections guided by how future frames read the cached history. This repository
provides inference with **GPTQ** and **TurboBoA**, with or without TRACER.
SVDQuant and DVD-Quant appear in the project page comparisons only.

| Model | `--model` | Checkpoints |
|---|---|---|
| HY-World 1.5 | `HYWorld` | W3A8, W4A8, W4A6 |
| Matrix-Game 2.0 | `MatrixGame2` | W3A8, W4A8 |
| LingBot-World 2.0 1.3B | `LingBotV2_1_3B` | W3A8, W4A8, W4A6 |
| LingBot-World 2.0 14B | `LingBotV2_14B` | W3A8, W4A8 |

## Preparation

### Environment

Use **Linux**, **Python 3.10**, an **NVIDIA Ada GPU (SM89)** and **CUDA
toolkit 12.4**. Install Git, Bash, Conda, the `patch` utility and a CUDA-compatible
C++ compiler. To get the TRACER source, clone the `main` branch or download
its source ZIP. For a Git checkout, run the following commands.

```bash
git clone --branch main --single-branch https://github.com/robbyant-research/TRACER.git
cd TRACER
```

If you downloaded the ZIP, skip the clone above and open the extracted
directory containing `benchmark.py`. If necessary, run
`chmod +x download_checkpoints.sh download_wbench.sh` to restore the
scripts' executable permissions. Inference works without a TRACER Git
checkout. In that case, reports retain a source signature and record
`git_commit` and `git_dirty` as `null`.

Run the remaining commands from the TRACER root in the same shell.
Point `CUDA_HOME` to your CUDA 12.4 toolkit.
The PyTorch wheels below use CUDA 12.1.

```bash
conda create -n tracer python=3.10 -y
conda activate tracer

export CUDA_HOME=/usr/local/cuda
export TRACER_CUDA_HOME="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
export HUMMING_COMPILER=nvcc
export TORCH_CUDA_ARCH_LIST=8.9

python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install ninja wheel packaging psutil
ninja --version
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

For quantized inference, prepare Humming once from a clean Git checkout
at the revision below, even if you downloaded TRACER as a ZIP. The
`upstream/humming-runtime` directory must be new. To reuse the installation
in a new shell, activate the environment and restore the exported variables.

```bash
git clone https://github.com/vllm-project/humming upstream/humming
git -C upstream/humming checkout befaa441f339300dab91f8caa469d516f63b8c86
python tools/setup_humming.py --source upstream/humming --target upstream/humming-runtime
export TRACER_HUMMING_ROOT="$PWD/upstream/humming-runtime"
```

### Model weights

Use [`download_checkpoints.sh`](download_checkpoints.sh) to download the base
model assets and a matched pair of quantized weights and TRACER corrections
from [Robbyant-Research/TRACER](https://huggingface.co/Robbyant-Research/TRACER).
The script uses the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
If an upstream model requires access, sign in with `hf auth login`.

Set `HF_RELEASE_REPO` once in your shell for all the examples below.
To override it for a single download, pass the model ID with `--repo`.

```bash
export HF_RELEASE_REPO="Robbyant-Research/TRACER"
export TRACER_DATA_ROOT="$HOME/tracer-assets"

# HY-World 1.5: GPTQ W4A8 + TRACER
./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" \
  --model HYWorld --method gptq --weight-bits 4 --variant tracer
```

The example saves `quant_model.pt` and `tracer.pt` together in
`$TRACER_DATA_ROOT/HYWorld/W4A8_GPTQ/`. The baseline uses only
`quant_model.pt`. Upstream model assets go under `$TRACER_DATA_ROOT/pretrained_models/`.

Across the four models, the two methods cover 20 checkpoint pairs.
The layout is `<model>/W<weight-bits>A<activation-bits>_<method>/`, using
`GPTQ` or `TurboBoA` for the method suffix. Always use both files from
the same directory for TRACER. The [model card](https://huggingface.co/Robbyant-Research/TRACER)
uses HY-World GPTQ W4A6 in its example. Add `--activation-bits 6` to both
the GPTQ W4A8 commands for HY-World to use that pair.

Choose a model ID from the table above, or use `--model all` to download all
models available at the selected precision. Use the same method and bit widths for
downloading and inference. A `tracer` download also supports `quant` runs.

| Option | Choices |
|---|---|
| `--method` | `gptq` (default), `turboboa` |
| `--weight-bits` | `3` or `4` (default) |
| `--activation-bits` | `8` (default) or `6` for W4A6 on HY-World and LingBot 1.3B |
| `--variant` | `tracer` for the pair, `quant` for the quantized model, `bf16` for base assets only, `all` (download default) for the pair and base assets |

All variants include the required base assets. The script also downloads the
shared T5/VAE assets needed by LingBot 1.3B. Add `--dry-run` to preview downloads,
or `--revision REF` to select a quantized/TRACER checkpoint revision.

### WBench data (optional for the bundled example)

Download the official [WBench dataset](https://huggingface.co/datasets/meituan-longcat/WBench)
with [`download_wbench.sh`](download_wbench.sh).

```bash
./download_wbench.sh --data-root "$TRACER_DATA_ROOT"
```

The dataset is saved under `$TRACER_DATA_ROOT/wbench/`, preserving the upstream
`cases/`, `images/` and `masks/` layout. Use `--revision REF` to select a dataset
revision or `--dry-run` to preview the command. Prepare a selected case as the
model input files described below before running inference.

## Quick Start

The commands use one sample per run. For a smoke test, the bundled LingBot
example supplies the four LingBot inputs and the image required by the other
two runners. For evaluation, replace the image, prompt and motion inputs with
matching conditions for each model.

### 1. Prepare an example

Each model uses its own text and motion-conditioning interface. The
table lists the files each preset reads from `--example-dir`.

| Model | Files read from `--example-dir` | Text and motion conditioning in the current preset |
|---|---|---|
| HY-World 1.5 | `image.jpg` | Uses the runner's built-in scene prompt and `--pose w-20`. Camera poses and intrinsics are constructed from this motion schedule. |
| Matrix-Game 2.0 | `image.jpg` | Uses the default `w,a,s,d` keyboard schedule, converted into keyboard/mouse controls. Text is not a model input. |
| LingBot-World 2.0 1.3B / 14B | `image.jpg`, `prompt.txt`, `poses.npy`, `intrinsics.npy` | Reads the prompt, camera poses and intrinsics from these files. |

A complete **LingBot** sample has four input files.

```text
example/
├── image.jpg
├── prompt.txt
├── poses.npy
└── intrinsics.npy
```

The bundled sample includes all four files. The default benchmark
requests 77 frames, so provide camera arrays covering at least 77 frames.
Downloading WBench does not create these arrays.

**HY-World uses a built-in prompt and motion schedule.** To use your own conditions, set the
runner options in the selected model presets in
[`configs/inference.json`](configs/inference.json). Use `--prompt` and `--pose`
for HY-World, or `--actions` / `--action-path` (keyboard/mouse NPZ) for
Matrix-Game. Apply the same inputs to the baseline and TRACER presets when
comparing them. These runner options are not top-level `benchmark.py` flags.

```bash
export TRACER_EXAMPLE_DIR="$PWD/third_party/model_backends/experiments/LingBot-v2/examples/shiba_wasd_1min"
```

### 2. Generate a video

Run **HY-World 1.5 with GPTQ W4A8 + TRACER** using the files from
[Model weights](#model-weights).

```bash
python benchmark.py --model HYWorld --method gptq --weight-bits 4 --variant tracer \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0 --topology single --warmup 0 --repeats 1 --output outputs/hyworld-gptq-w4a8-tracer
```

Choose a new or empty output directory for each run. In this example,
`outputs/hyworld-gptq-w4a8-tracer/` contains `results.json`,
`tracer/metrics.json` and the MP4 under `tracer/video/`. LingBot checks the
decoded frame count and resolution before publishing a video. Encoding and
validation are outside the generation timer.

The next three examples include their model-specific download steps.
Skip a download if its files are already in place.

<details>
<summary><b>Matrix-Game 2.0</b></summary>

```bash
./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" \
  --model MatrixGame2 --method gptq --weight-bits 4 --variant tracer

python benchmark.py --model MatrixGame2 --method gptq --weight-bits 4 --variant tracer \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0 --topology single --warmup 0 --repeats 1 --output outputs/matrixgame2-gptq-w4a8-tracer
```

</details>

<details>
<summary><b>LingBot-World 2.0 1.3B</b></summary>

```bash
./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" \
  --model LingBotV2_1_3B --method gptq --weight-bits 4 --variant tracer

python benchmark.py --model LingBotV2_1_3B --method gptq --weight-bits 4 --variant tracer \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0 --topology single --warmup 0 --repeats 1 --output outputs/lingbot-1.3b-gptq-w4a8-tracer
```

</details>

<details>
<summary><b>LingBot-World 2.0 14B</b></summary>

This example uses four GPUs with context parallelism. Each rank writes to
its own directory. For this command, the first video is at
`outputs/lingbot-14b-gptq-w4a8-tracer/tracer/rank0/GPTQ-W4+TRACER/video/video.mp4`.
Single-GPU inference is also supported and requires a 48 GiB GPU with
sufficient free memory.

```bash
./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" \
  --model LingBotV2_14B --method gptq --weight-bits 4 --variant tracer

python benchmark.py --model LingBotV2_14B --method gptq --weight-bits 4 --variant tracer \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0,1,2,3 --topology cp4 --warmup 0 --repeats 1 --output outputs/lingbot-14b-gptq-w4a8-tracer
```

</details>

### 3. Select quantization and TRACER

Use `--weight-bits 3` for **W3A8** or `--weight-bits 4` for **W4A8**.
For **W4A6**, use `--weight-bits 4 --activation-bits 6` on HY-World or LingBot 1.3B.
Each supported precision works with all four configurations.

| Configuration | Options |
|---|---|
| GPTQ | `--method gptq --variant quant` |
| GPTQ + TRACER | `--method gptq --variant tracer` |
| TurboBoA | `--method turboboa --variant quant` |
| TurboBoA + TRACER | `--method turboboa --variant tracer` |

The following commands download and run **TurboBoA W3A8 + TRACER**.

```bash
./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" \
  --model HYWorld --method turboboa --weight-bits 3 --variant tracer

python benchmark.py --model HYWorld --method turboboa --weight-bits 3 --variant tracer \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0 --topology single --warmup 0 --repeats 1 --output outputs/hyworld-turboboa-w3a8-tracer
```

To run **LingBot 1.3B with GPTQ W4A6 + TRACER**, prepare a LingBot example and run the following commands.

```bash
./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" \
  --model LingBotV2_1_3B --method gptq --weight-bits 4 --activation-bits 6 --variant tracer

python benchmark.py --model LingBotV2_1_3B --method gptq --weight-bits 4 --activation-bits 6 \
  --variant tracer --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0 --topology single --warmup 0 --repeats 1 --output outputs/lingbot-1.3b-gptq-w4a6-tracer
```

W4A6 keeps the weights packed at 4 bits and quantizes each activation token
to the signed range `[-31, 31]`. The kernels store these codes in INT8 lanes
and accumulate in INT32. W4A6 outputs go to `<output>/W4A6/`.

<details>
<summary><b>Multi-GPU inference and timing</b></summary>

| `--topology` | GPUs | Models |
|---|---|---|
| `single` | One, e.g. `--gpus 0` | All four models |
| `async-vae` | Two, e.g. `--gpus 0,1` | All four models |
| `cp4` | Four, e.g. `--gpus 0,1,2,3` | LingBot 1.3B and 14B |

GPU IDs must be distinct and their count must match the topology. LingBot CP4
uses CPU text encoding by default. To match the text-encoder placement in
the project page's LingBot 14B efficiency comparison, use `--gpu-t5` for
the GPTQ W4A8 + TRACER run and leave it off for BF16. Use separate output
directories for the two runs.

Add `--dry-run` to preview the resolved command without loading model weights.
For timing measurements, omit `--warmup 0 --repeats 1` to use five warmups and
five measured generations.

</details>

<details>
<summary><b>BF16 inference</b></summary>

For BF16, use `--variant bf16` for downloading and inference. You can reuse
base assets downloaded for quantized inference. HY-World and LingBot each
require an independent, clean Git checkout from the official HTTPS URL
and the corresponding `--official-root`. Keep their Git metadata intact.
Matrix-Game uses its bundled implementation.

**HY-World 1.5** imports `remote_pdb` at startup in the following official
revision. Install that dependency only for this BF16 example.

```bash
python -m pip install remote-pdb
git clone https://github.com/Tencent-Hunyuan/HY-WorldPlay upstream/HY-WorldPlay
git -C upstream/HY-WorldPlay checkout 1588e1336e842b03b0a7860c654ebd7c46bb065e

./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" --model HYWorld --variant bf16

python benchmark.py --model HYWorld --variant bf16 --official-root upstream/HY-WorldPlay \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0 --topology single --warmup 0 --repeats 1 --output outputs/hyworld-bf16
```

**LingBot-World 2.0** uses the same upstream checkout for both model sizes.
The example below runs the 14B model with CPU text encoding on four GPUs.

```bash
git clone https://github.com/Robbyant/lingbot-world-v2 upstream/lingbot-world-v2
git -C upstream/lingbot-world-v2 checkout 1895d300d8ac936401689b26389f51cbd36530eb

./download_checkpoints.sh --data-root "$TRACER_DATA_ROOT" --model LingBotV2_14B --variant bf16

python benchmark.py --model LingBotV2_14B --variant bf16 --official-root upstream/lingbot-world-v2 \
  --data-root "$TRACER_DATA_ROOT" --example-dir "$TRACER_EXAMPLE_DIR" \
  --gpus 0,1,2,3 --topology cp4 --warmup 0 --repeats 1 --output outputs/lingbot-14b-bf16
```

Use an explicit `--variant` when running a single configuration. The
`benchmark.py` default, `all`, also runs BF16 and requires the relevant
official checkout for HY-World and LingBot.

</details>

## Citation

If you find [TRACER](https://arxiv.org/abs/2612.35525) helpful in your research, we would appreciate a citation.

```bibtex
@article{yuan2026tracer,
  title={TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models},
  author={Yuan, Yufeng and Li, Shuaiting and Wang, Jiahao and Chen, Jingye and Wang, Qiuyu and Ouyang, Hao and Shen, Yujun and Shen, Haibin and Yao, Yao},
  journal={arXiv preprint arXiv:2612.35525},
  year={2026}
}
```

## Acknowledgements

We thank the authors of HY-WorldPlay, Matrix-Game, LingBot-World, Humming,
Nunchaku and WBench for their open-source contributions. Component licenses
and notices are listed in [third_party/NOTICE.md](third_party/NOTICE.md).

## License

The original TRACER inference code is released under [Apache-2.0](LICENSE.txt).
Third-party code, datasets, model weights and outputs are subject to their
applicable terms. Review the [HY-WorldPlay](third_party/model_backends/licenses/HY-WorldPlay.txt)
and [HunyuanVideo 1.5](third_party/model_backends/licenses/HunyuanVideo-1.5.txt)
agreements for territorial and redistribution restrictions. LingBot lists
[CC BY-NC-SA 4.0](https://github.com/Robbyant/lingbot-world-v2/blob/main/LICENSE.txt)
for its upstream code and model weights.
