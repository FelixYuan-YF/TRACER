"""HY chunk and phase tracking helpers.

Modified for TRACER; see third_party/NOTICE.md.
"""

from __future__ import annotations
import contextlib
import contextvars
import fnmatch
import types
from typing import Iterable, Iterator, Optional
import torch.nn as nn

PHASE_OFF = "off"
PHASE_CONTEXT = "context"
PHASE_STEP0 = "step0"
PHASE_LATER = "later"
PHASES = (PHASE_CONTEXT, PHASE_STEP0)
ACTIVE_PHASES = (PHASE_CONTEXT, PHASE_STEP0, PHASE_LATER)
_CURRENT_PHASE = contextvars.ContextVar("hyworld_quant_phase", default=PHASE_OFF)
_CURRENT_CHUNK = contextvars.ContextVar("hyworld_quant_chunk", default=-1)
_CURRENT_DENOISE_STEP = contextvars.ContextVar("hyworld_quant_denoise_step", default=-1)
_CURRENT_ROLLOUT = contextvars.ContextVar("hyworld_quant_rollout", default=-1)


@contextlib.contextmanager
def phase_scope(
    phase: str,
    *,
    chunk_index: int = -1,
    denoise_step: int = -1,
    rollout_index: int = -1,
) -> Iterator[None]:
    token = _CURRENT_PHASE.set(phase)
    chunk_token = _CURRENT_CHUNK.set(int(chunk_index))
    step_token = _CURRENT_DENOISE_STEP.set(int(denoise_step))
    rollout_token = _CURRENT_ROLLOUT.set(int(rollout_index))
    try:
        yield
    finally:
        _CURRENT_ROLLOUT.reset(rollout_token)
        _CURRENT_DENOISE_STEP.reset(step_token)
        _CURRENT_CHUNK.reset(chunk_token)
        _CURRENT_PHASE.reset(token)


def current_phase() -> str:
    return _CURRENT_PHASE.get()


def current_chunk_index() -> int:
    return int(_CURRENT_CHUNK.get())


def current_denoise_step() -> int:
    return int(_CURRENT_DENOISE_STEP.get())


def current_rollout_index() -> int:
    return int(_CURRENT_ROLLOUT.get())


class TransformerPhaseDispatcher:
    """Mark context-forward, first denoising, and later denoising calls."""

    def __init__(self, transformer: nn.Module):
        self.transformer = transformer
        self.original_forward = transformer.forward
        self.chunk_index: Optional[int] = None
        self.denoise_step = 0
        self.counts = {PHASE_CONTEXT: 0, PHASE_STEP0: 0, PHASE_LATER: 0}
        dispatcher = self

        def dispatched_forward(_module, *args, **kwargs):
            is_cache = bool(kwargs.get("is_cache", False))
            if is_cache:
                phase = PHASE_CONTEXT
                denoise_step = -1
            else:
                if dispatcher.chunk_index is None:
                    raise RuntimeError(
                        "begin_chunk() must be called before HY transformer forward"
                    )
                denoise_step = dispatcher.denoise_step
                phase = PHASE_STEP0 if denoise_step == 0 else PHASE_LATER
                dispatcher.denoise_step += 1
            dispatcher.counts[phase] += 1
            with phase_scope(
                phase,
                chunk_index=(
                    -1 if dispatcher.chunk_index is None else dispatcher.chunk_index
                ),
                denoise_step=denoise_step,
            ):
                return dispatcher.original_forward(*args, **kwargs)

        transformer.forward = types.MethodType(dispatched_forward, transformer)

    def begin_chunk(self, chunk_index: int) -> None:
        self.chunk_index = int(chunk_index)
        self.denoise_step = 0

    def reset(self) -> None:
        self.chunk_index = None
        self.denoise_step = 0

    def reset_counts(self) -> None:
        for phase in self.counts:
            self.counts[phase] = 0

    def remove(self) -> None:
        self.transformer.forward = self.original_forward


class PhaseAwarePipeline:
    """Proxy that provides explicit chunk boundaries to the phase dispatcher."""

    def __init__(self, pipeline, dispatcher: TransformerPhaseDispatcher):
        object.__setattr__(self, "_pipeline", pipeline)
        object.__setattr__(self, "_dispatcher", dispatcher)

    def __getattr__(self, name):
        return getattr(self._pipeline, name)

    def __setattr__(self, name, value):
        if name in {"_pipeline", "_dispatcher"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._pipeline, name, value)

    def __call__(self, *args, **kwargs):
        chunk_index = kwargs.get("chunk_i")
        if chunk_index is None:
            raise RuntimeError("HY phase-aware pipeline requires chunk_i")
        self._dispatcher.begin_chunk(int(chunk_index))
        return self._pipeline(*args, **kwargs)


class PhaseRuntime:
    """Install explicit per-chunk phase dispatching on a HY runner."""

    def __init__(self, runner):
        self.runner = runner
        self.original_pipeline = runner.pipe
        self.dispatcher = TransformerPhaseDispatcher(self.original_pipeline.transformer)
        runner.pipe = PhaseAwarePipeline(self.original_pipeline, self.dispatcher)

    @property
    def counts(self):
        return self.dispatcher.counts

    def reset(self) -> None:
        self.dispatcher.reset()

    def reset_counts(self) -> None:
        self.dispatcher.reset_counts()

    def remove(self) -> None:
        self.runner.pipe = self.original_pipeline
        self.dispatcher.remove()


def parse_target_patterns(value: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        patterns = tuple((item.strip() for item in value.split(",") if item.strip()))
    else:
        patterns = tuple((str(item).strip() for item in value if str(item).strip()))
    if not patterns:
        raise ValueError("At least one phase-adapter target pattern is required")
    return patterns


def matches_target(name: str, patterns: Iterable[str]) -> bool:
    return any(
        (
            fnmatch.fnmatch(name, pattern)
            or fnmatch.fnmatch(name, f"*.{pattern}")
            or name.endswith(pattern)
            for pattern in patterns
        )
    )
