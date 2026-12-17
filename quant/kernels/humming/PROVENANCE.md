# Humming source attribution

Source: [Humming](https://github.com/vllm-project/humming),
commit `befaa441f339300dab91f8caa469d516f63b8c86`.
License: [Apache-2.0](LICENSE).

[`setup_humming.py`](../../../tools/setup_humming.py) creates an isolated source
copy and omits unavailable E8M0 dtype registrations on PyTorch 2.5.
[`fp32-channel-scale.patch`](fp32-channel-scale.patch) modifies the CUDA scale
loader and epilogue to apply FP32 channel scales and bias before the output cast.
Original copyright and modification notices are retained in the source files.
