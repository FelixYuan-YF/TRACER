"""NCCL rank and process-group helpers used by inference."""

from __future__ import annotations

import os
from quant.runtime_env import get_env
from datetime import timedelta

import torch
import torch.distributed as dist




def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def process_group_timeout_seconds() -> int:
    """Return the timeout used by distributed inference."""
    try:
        value = int(get_env("TRACER_NCCL_TIMEOUT_SECONDS", "21600"))
    except ValueError as error:
        raise ValueError("TRACER_NCCL_TIMEOUT_SECONDS must be an integer") from error
    if value <= 0:
        raise ValueError("TRACER_NCCL_TIMEOUT_SECONDS must be positive")
    return value


def initialize_from_torchrun() -> bool:
    """Initialize NCCL when launched by torchrun; return whether we own it."""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return False
    torch.cuda.set_device(local_rank())
    if dist.is_initialized():
        return False
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=process_group_timeout_seconds()),
    )
    return True




def barrier() -> None:
    if is_distributed():
        dist.barrier()


















