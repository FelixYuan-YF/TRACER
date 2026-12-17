"""Read HY-WorldPlay image-to-video manifests and inputs."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch


_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")

_CAMERA_ACTION_ALIASES = {
    "w": "w",
    "forward": "w",
    "s": "s",
    "backward": "s",
    "back": "s",
    "a": "a",
    "strafe_left": "a",
    "move_left": "a",
    "d": "d",
    "strafe_right": "d",
    "move_right": "d",
    "left": "left",
    "arrowleft": "left",
    "left_arrow": "left",
    "yaw_left": "left",
    "right": "right",
    "arrowright": "right",
    "right_arrow": "right",
    "yaw_right": "right",
    "up": "up",
    "arrowup": "up",
    "up_arrow": "up",
    "pitch_up": "up",
    "down": "down",
    "arrowdown": "down",
    "down_arrow": "down",
    "pitch_down": "down",
    "←": "left",
    "→": "right",
    "↑": "up",
    "↓": "down",
}


@dataclass(frozen=True)
class HYWorldI2VSample:
    sample_id: str
    prompt: str
    image_path: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def safe_id(self) -> str:
        value = _SAFE_ID.sub("-", self.sample_id).strip("-._")
        return value or "sample"


def normalize_camera_action(action: Any) -> str:
    """Map WBench-style navigation tokens to HY-WorldPlay pose commands."""
    value = str(action).strip()
    raw_components = [part.strip() for part in value.split("+")]
    if not all(raw_components):
        raise ValueError(f"Invalid combined camera action {value!r}")
    components = []
    axes = {}
    action_axes = {
        "w": "forward",
        "s": "forward",
        "a": "strafe",
        "d": "strafe",
        "left": "yaw",
        "right": "yaw",
        "up": "pitch",
        "down": "pitch",
    }
    for raw_component in raw_components:
        normalized = re.sub(r"[\s-]+", "_", raw_component.lower())
        try:
            component = _CAMERA_ACTION_ALIASES[normalized]
        except KeyError as error:
            supported = (
                "W/A/S/D, left/right/up/down, Arrow* aliases, and + combinations"
            )
            raise ValueError(
                f"Unsupported camera action {value!r}; expected {supported}"
            ) from error
        axis = action_axes[component]
        previous = axes.get(axis)
        if previous is not None and previous != component:
            raise ValueError(
                f"Camera action {value!r} contains conflicting {axis} controls"
            )
        axes[axis] = component
        if component not in components:
            components.append(component)
    return "+".join(components)


def hyworld_pose_string_to_motions(pose_string: str) -> list[dict[str, float]]:
    """Parse HY-World pose strings, including simultaneous ``W+A`` controls."""
    motions = []
    for raw_command in str(pose_string).split(","):
        command = raw_command.strip()
        if not command:
            continue
        try:
            raw_action, raw_duration = command.rsplit("-", 1)
            duration = int(float(raw_duration.strip()))
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Invalid pose command {command!r}; expected action-duration"
            ) from error
        if duration < 0:
            raise ValueError(f"Pose duration must be non-negative: {command!r}")
        action = normalize_camera_action(raw_action)
        motion: dict[str, float] = {}
        for component in action.split("+"):
            if component == "w":
                motion["forward"] = 0.08
            elif component == "s":
                motion["forward"] = -0.08
            elif component == "a":
                motion["right"] = -0.08
            elif component == "d":
                motion["right"] = 0.08
            elif component == "up":
                motion["pitch"] = math.radians(3)
            elif component == "down":
                motion["pitch"] = -math.radians(3)
            elif component == "left":
                motion["yaw"] = -math.radians(3)
            elif component == "right":
                motion["yaw"] = math.radians(3)
        motions.extend(dict(motion) for _ in range(duration))
    if not motions:
        raise ValueError("Pose string produced no camera motions")
    return motions


def hyworld_pose_string_to_json(pose_string: str) -> dict[str, dict[str, Any]]:
    """Build the exact HY-World camera JSON format for single/combined controls."""
    transform = np.eye(4, dtype=np.float64)
    poses = [transform.copy()]
    for motion in hyworld_pose_string_to_motions(pose_string):
        yaw = motion.get("yaw", 0.0)
        if yaw:
            cosine, sine = math.cos(yaw), math.sin(yaw)
            rotation = np.array(
                [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
            )
            transform[:3, :3] = transform[:3, :3] @ rotation
        pitch = motion.get("pitch", 0.0)
        if pitch:
            cosine, sine = math.cos(pitch), math.sin(pitch)
            rotation = np.array(
                [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]]
            )
            transform[:3, :3] = transform[:3, :3] @ rotation
        local_translation = np.array(
            [motion.get("right", 0.0), 0.0, motion.get("forward", 0.0)]
        )
        transform[:3, 3] += transform[:3, :3] @ local_translation
        poses.append(transform.copy())
    intrinsic = [
        [969.6969696969696, 0.0, 960.0],
        [0.0, 969.6969696969696, 540.0],
        [0.0, 0.0, 1.0],
    ]
    return {
        str(index): {"extrinsic": pose.tolist(), "K": intrinsic}
        for index, pose in enumerate(poses)
    }


def hyworld_pose_to_input(
    pose_data: str | dict[str, Any], latent_num: int, tps: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert HY camera JSON without importing its distributed CLI module.

    Importing ``hyvideo.generate`` creates an SP device mesh. Keeping camera
    conversion here avoids initializing a second distributed topology.
    """
    if isinstance(pose_data, str):
        if pose_data.endswith(".json"):
            pose_json = json.loads(Path(pose_data).read_text(encoding="utf-8"))
        else:
            pose_json = hyworld_pose_string_to_json(pose_data)
    elif isinstance(pose_data, dict):
        pose_json = pose_data
    else:
        raise ValueError(
            f"Invalid pose_data type: {type(pose_data)}; expected str or dict"
        )
    pose_keys = list(pose_json)
    if len(pose_keys) != int(latent_num):
        raise ValueError(
            f"Pose contains {len(pose_keys)} latents, expected {latent_num}"
        )
    intrinsics = []
    w2cs = []
    for index in range(int(latent_num)):
        item = pose_json[pose_keys[index]]
        c2w = np.asarray(item["extrinsic"], dtype=np.float64)
        w2cs.append(np.linalg.inv(c2w))
        intrinsic = np.asarray(item["K"], dtype=np.float64).copy()
        intrinsic[0, 0] /= intrinsic[0, 2] * 2
        intrinsic[1, 1] /= intrinsic[1, 2] * 2
        intrinsic[0, 2] = intrinsic[1, 2] = 0.5
        intrinsics.append(intrinsic)

    w2cs_array = np.asarray(w2cs)
    c2ws = np.linalg.inv(w2cs_array)
    relative = np.zeros_like(c2ws)
    relative[0] = c2ws[0]
    relative[1:] = np.linalg.inv(c2ws[:-1]) @ c2ws[1:]
    translation = np.zeros((len(relative), 4), dtype=np.int32)
    rotation = np.zeros((len(relative), 4), dtype=np.int32)
    from scipy.spatial.transform import Rotation

    for index in range(1, len(relative)):
        direction = relative[index, :3, 3]
        norm = np.linalg.norm(direction)
        angles = (
            np.degrees(np.arccos((direction / norm).clip(-1.0, 1.0)))
            if norm > 1e-4
            else np.zeros(3)
        )
        euler = Rotation.from_matrix(relative[index, :3, :3]).as_euler(
            "xyz", degrees=True
        )
        if norm > 1e-4 and (
            not tps or (abs(euler[1]) < 5e-2 and abs(euler[0]) < 5e-2)
        ):
            if angles[2] < 60:
                translation[index, 0] = 1
            elif angles[2] > 120:
                translation[index, 1] = 1
            if angles[0] < 60:
                translation[index, 2] = 1
            elif angles[0] > 120:
                translation[index, 3] = 1
        if euler[1] > 5e-2:
            rotation[index, 0] = 1
        elif euler[1] < -5e-2:
            rotation[index, 1] = 1
        if euler[0] > 5e-2:
            rotation[index, 2] = 1
        elif euler[0] < -5e-2:
            rotation[index, 3] = 1

    labels = {
        (0, 0, 0, 0): 0,
        (1, 0, 0, 0): 1,
        (0, 1, 0, 0): 2,
        (0, 0, 1, 0): 3,
        (0, 0, 0, 1): 4,
        (1, 0, 1, 0): 5,
        (1, 0, 0, 1): 6,
        (0, 1, 1, 0): 7,
        (0, 1, 0, 1): 8,
    }

    def to_label(values: np.ndarray) -> torch.Tensor:
        try:
            return torch.tensor([labels[tuple(row.tolist())] for row in values])
        except KeyError as error:
            raise ValueError(f"Unsupported simultaneous pose axes: {error.args[0]}") from error

    action = to_label(translation) * 9 + to_label(rotation)
    return (
        torch.as_tensor(w2cs_array),
        torch.as_tensor(np.asarray(intrinsics)),
        action,
    )


def camera_actions_to_pose(actions: Sequence[Any], total_latents: int) -> str:
    """Expand an ordered action list over exactly ``total_latents`` latents."""
    normalized = [normalize_camera_action(action) for action in actions]
    if not normalized:
        raise ValueError("At least one camera action is required")
    total_latents = int(total_latents)
    if total_latents < len(normalized):
        raise ValueError(
            f"Cannot fit {len(normalized)} actions into {total_latents} latents"
        )
    base, remainder = divmod(total_latents, len(normalized))
    durations = [base + (index < remainder) for index in range(len(normalized))]
    return ",".join(
        f"{action}-{int(duration)}"
        for action, duration in zip(normalized, durations)
    )


def metadata_pose(
    metadata: dict[str, Any], total_latents: int
) -> tuple[str, str] | None:
    """Resolve an optional per-sample pose embedded in manifest metadata.

    ``pose_actions`` is preferred because it can be rescaled for short
    trajectory extraction and long inference while preserving every turn.
    A literal ``pose`` remains supported for custom trajectories.
    """
    pose_id = str(metadata.get("pose_id") or "manifest").strip() or "manifest"
    actions = metadata.get("pose_actions")
    if actions is not None:
        if not isinstance(actions, list):
            raise ValueError("I2V manifest pose_actions must be a JSON list")
        return pose_id, camera_actions_to_pose(actions, total_latents)
    pose = metadata.get("pose")
    if pose is None:
        return None
    pose = str(pose).strip()
    if not pose:
        raise ValueError("I2V manifest pose must not be empty")
    return pose_id, pose


def _manifest_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(
                    f"I2V manifest line {line_number} must be a JSON object"
                )
            rows.append(value)
        return rows
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list) or not all(
            isinstance(item, dict) for item in value
        ):
            raise ValueError("JSON I2V manifest must contain a list of objects")
        return value
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError("I2V manifest must use .jsonl, .json, or .csv")


def load_i2v_manifest(
    manifest_path: str | Path,
    limit: int | None = None,
    *,
    require_images: bool = True,
) -> list[HYWorldI2VSample]:
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"I2V manifest does not exist: {path}")
    if limit is not None and limit <= 0:
        raise ValueError("I2V manifest limit must be positive")
    rows = _manifest_rows(path)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"I2V manifest is empty: {path}")

    samples = []
    seen_ids = set()
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id") or row.get("id") or index).strip()
        prompt = str(row.get("prompt") or row.get("text") or "").strip()
        image_value = row.get("image_path") or row.get("image")
        if not prompt:
            raise ValueError(f"I2V manifest row {index} has an empty prompt")
        if not image_value:
            raise ValueError(f"I2V manifest row {index} has no image_path")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate I2V sample_id: {sample_id}")
        seen_ids.add(sample_id)
        image_path = Path(str(image_value)).expanduser()
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        image_path = image_path.resolve()
        if require_images and not image_path.is_file():
            raise FileNotFoundError(
                f"I2V image for sample {sample_id!r} does not exist: {image_path}"
            )
        reserved = {"sample_id", "id", "prompt", "text", "image_path", "image"}
        metadata = {
            str(key): value for key, value in row.items() if key not in reserved
        }
        samples.append(
            HYWorldI2VSample(
                sample_id=sample_id,
                prompt=prompt,
                image_path=str(image_path),
                metadata=metadata,
            )
        )
    return samples


def write_i2v_manifest(
    samples: Iterable[HYWorldI2VSample],
    destination: str | Path,
    *,
    relative_images: bool = True,
) -> Path:
    path = Path(destination).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in samples:
        row = asdict(sample)
        metadata = row.pop("metadata")
        image_path = Path(row["image_path"]).expanduser().resolve()
        if relative_images:
            try:
                row["image_path"] = str(image_path.relative_to(path.parent))
            except ValueError:
                row["image_path"] = str(image_path)
        row.update(metadata)
        rows.append(row)
    if not rows:
        raise ValueError("Cannot write an empty I2V manifest")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def select_candidate_indices(
    total: int,
    count: int,
    *,
    mode: str,
    seed: int,
) -> list[int]:
    if total <= 0:
        raise ValueError("No I2V samples are available")
    if count <= 0 or count > total:
        raise ValueError(f"candidate count must be in [1, {total}]")
    if mode == "head":
        return list(range(count))
    if mode == "uniform":
        if count == 1:
            return [0]
        return [round(index * (total - 1) / (count - 1)) for index in range(count)]
    if mode == "random":
        import random

        indices = list(range(total))
        random.Random(seed).shuffle(indices)
        return sorted(indices[:count])
    raise ValueError("candidate mode must be head, uniform, or random")


def subset_i2v_samples(
    samples: Sequence[HYWorldI2VSample], indices: Sequence[int]
) -> list[HYWorldI2VSample]:
    return [samples[int(index)] for index in indices]
