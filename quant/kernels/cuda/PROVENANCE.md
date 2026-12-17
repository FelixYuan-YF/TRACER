# Nunchaku source attribution

Source: [Nunchaku](https://github.com/nunchaku-tech/nunchaku), MIT HAN Lab,
commit `302e0e97024ebd68688fe890e5df83731edf7b54`.
License: [Apache-2.0](upstream/LICENCE.txt).

Unchanged upstream `gemm_w8a8.cuh` and `gemm_base.cuh` are retained in
`upstream/`; [SHA256.json](upstream/SHA256.json) records their hashes.

`gemm_wxa8.cuh` is a modified derivative of `GEMM_W8A8`: `mma()` and
`compute()` are copied from upstream, and the register prefetch loop is adapted.
Modifications add W3/W4 weight packing and decoding, affine zero points,
FP32 group scales, tile dispatch, output tails and bias handling.
`kernels.cu` adds PyTorch bindings and activation quantization/layout helpers.

`dvd.cu`, `dvd_input.cu` and `humming_input.cu` are local CUDA helpers;
they are not copied Nunchaku kernels. Original copyright and modification
notices are retained in the source files.
