# Vendored Matrix-Game-2

Source: https://github.com/SkyworkAI/Matrix-Game/tree/71c3cd7f741311f8100f6cf9cde942b6c1378d11/Matrix-Game-2

`UPSTREAM.json` records the pinned commit, original Git blob identities and
vendored SHA-256 hashes. This directory includes inference and demo code,
configuration and dependency files. The TensorRT export utility, media,
papers and checkpoints are omitted. Standalone upstream demos may reference
omitted demo assets. Inference entry points accept user-supplied images.

The import preserves upstream copyright headers and adds missing terminal
newlines. Two derivation docstrings were edited in `utils/scheduler.py`
and `utils/wan_wrapper.py`. Runtime integration is implemented in
`runners/matrixgame2_runtime.py`, outside this directory.

Matrix-Game's root MIT license is included as `LICENSE`. The upstream
`wan/README.md` identifies Wan-derived code as Apache-2.0; its notices are
retained and the standard license text is provided as `WAN-LICENSE.txt`.
This import does not replace the individual upstream copyright notices.

These are ordinary tracked files, not a submodule or an external source tree.
Do not run `setup.py` to install generic `wan`/`pipeline` packages into the
environment: the runtime resolves its bundled packages directly. Python/CUDA
dependencies still need to be installed separately.
