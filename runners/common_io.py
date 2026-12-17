"""Prompt loading and distributed runtime cleanup.

Modified for TRACER; see third_party/NOTICE.md.
"""

from __future__ import annotations
import os
from pathlib import Path
import torch


def load_prompts(
    prompt: str | None, prompts_file: str | os.PathLike[str] | None, limit: int | None
) -> list[str]:
    if prompts_file is not None:
        prompts = [
            line.strip()
            for line in Path(prompts_file)
            .expanduser()
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
    elif prompt:
        prompts = [prompt]
    else:
        raise ValueError("Provide --prompt or --prompts-file")
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        prompts = prompts[:limit]
    if not prompts:
        raise ValueError("No prompts were found")
    return prompts


def destroy_process_group() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() > 1:
            torch.distributed.barrier()
        torch.distributed.destroy_process_group()
