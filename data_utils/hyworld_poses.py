"""Deterministic prompt-conditioned pose assignment for HY-WorldPlay."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class PoseSpec:
    pose_id: str
    value: str


def _safe_pose_id(value: str, fallback: str) -> str:
    value = _SAFE_ID.sub("-", value.strip()).strip("-._")
    return value or fallback


def load_pose_file(path_value: str, *, require_unique_ids: bool = False) -> list[PoseSpec]:
    """Load ``pose_id<TAB>pose`` records from a text file.

    A pose may be an inline HY-WorldPlay command string or a JSON path. Relative
    JSON paths are resolved relative to the text file.
    """
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HY-WorldPlay pose pool does not exist: {path}")

    poses: list[PoseSpec] = []
    seen_ids: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            raw_id, value = line.split("\t", 1)
            pose_id = _safe_pose_id(raw_id, f"pose-{len(poses):02d}")
        else:
            value = line
            pose_id = f"pose-{len(poses):02d}"
        value = value.strip()
        if not value:
            raise ValueError(f"Empty pose at {path}:{line_number}")
        if value.endswith(".json"):
            json_path = Path(value).expanduser()
            if not json_path.is_absolute():
                json_path = path.parent / json_path
            value = str(json_path.resolve())
        if require_unique_ids and pose_id in seen_ids:
            raise ValueError(f"Duplicate pose id {pose_id!r} in {path}")
        previous_value = seen_ids.get(pose_id)
        if previous_value is not None and previous_value != value:
            raise ValueError(
                f"Pose id {pose_id!r} maps to multiple trajectories in {path}"
            )
        seen_ids[pose_id] = value
        poses.append(PoseSpec(pose_id, value))

    if not poses:
        raise ValueError(f"No poses found in {path}")
    return poses


def load_pose_pool(default_pose: str, poses_file: str | None = None) -> list[PoseSpec]:
    """Load a reusable pose pool, or return the legacy single pose."""
    if not poses_file:
        return [PoseSpec("fixed", default_pose)]
    return load_pose_file(poses_file, require_unique_ids=True)


def load_pose_schedule(path: str, expected_count: int | None = None) -> list[PoseSpec]:
    """Load a line-aligned pose schedule and optionally take its required prefix."""
    poses = load_pose_file(path)
    if expected_count is not None:
        expected_count = int(expected_count)
        if len(poses) < expected_count:
            raise ValueError(
                f"Pose schedule {Path(path).expanduser()} has {len(poses)} entries, "
                f"but {expected_count} prompt entries are required"
            )
        poses = poses[:expected_count]
    return poses


def pose_for_prompt(prompt: str, poses: Sequence[PoseSpec], seed: int = 0) -> PoseSpec:
    """Choose a reproducible pseudo-random pose independent of prompt order."""
    if not poses:
        raise ValueError("poses must not be empty")
    digest = hashlib.sha256(f"{int(seed)}\0{prompt}".encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], byteorder="big", signed=False) % len(poses)
    return poses[index]


def pose_pool_metadata(poses: Sequence[PoseSpec], seed: int) -> dict:
    return {
        "assignment": "sha256(prompt, pose_seed) modulo pose_count",
        "pose_seed": int(seed),
        "poses": [{"id": item.pose_id, "value": item.value} for item in poses],
    }


def write_pose_schedule(path: str, poses: Sequence[PoseSpec]) -> None:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(f"{item.pose_id}\t{item.value}\n" for item in poses),
        encoding="utf-8",
    )
