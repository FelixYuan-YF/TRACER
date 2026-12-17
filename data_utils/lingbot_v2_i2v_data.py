"""Adapt ordered WBench I2V manifests to LingBot camera-pose directories."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from data_utils.hyworld_i2v_data import hyworld_pose_string_to_json, metadata_pose


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-._") or "sample"


def _interpolate_camera_poses(poses: np.ndarray, frame_num: int) -> np.ndarray:
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2:
        raise ValueError("LingBot WBench camera poses must have shape [N>=2, 4, 4]")
    if frame_num <= 1:
        raise ValueError("LingBot WBench frame_num must be greater than one")
    source = np.linspace(0.0, 1.0, len(poses), dtype=np.float64)
    target = np.linspace(0.0, 1.0, int(frame_num), dtype=np.float64)
    translations = interp1d(source, poses[:, :3, 3], axis=0)(target)
    quaternions = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    for index in range(1, len(quaternions)):
        if np.dot(quaternions[index], quaternions[index - 1]) < 0:
            quaternions[index] *= -1
    rotations = Slerp(source, Rotation.from_quat(quaternions))(target).as_matrix()
    output = np.zeros((frame_num, 4, 4), dtype=np.float32)
    output[:, :3, :3] = rotations
    output[:, :3, 3] = translations
    output[:, 3, 3] = 1.0
    return output


def _atomic_save_npy(path: Path, value: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def materialize_wbench_action_path(
    *,
    sample_id: str,
    metadata: dict,
    frame_num: int,
    cache_root: str | Path,
    intrinsics_path: str | Path,
    reference_latents: int = 56,
    camera_frame_num: int | None = None,
) -> Path:
    """Create LingBot camera files from the same ordered WBench action row as HY."""
    camera_frames = int(camera_frame_num or frame_num)
    if frame_num <= 1 or camera_frames < frame_num:
        raise ValueError("Camera frame count must cover the requested video frames")
    resolved = metadata_pose(metadata, int(reference_latents))
    if resolved is None:
        raise ValueError(f"WBench sample {sample_id!r} has no pose_actions or pose")
    pose_id, pose_string = resolved
    cache_key = f"{sample_id}\0{pose_id}\0{pose_string}\0{frame_num}"
    if camera_frames != frame_num:
        cache_key += f"\0prefix-of-{camera_frames}"
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    destination = (
        Path(cache_root).expanduser().resolve()
        / f"{_safe_id(sample_id)}-f{int(frame_num)}-{digest}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    poses_path = destination / "poses.npy"
    intrinsics_output = destination / "intrinsics.npy"
    metadata_output = destination / "metadata.json"
    if poses_path.is_file() and intrinsics_output.is_file() and metadata_output.is_file():
        return destination

    pose_json = hyworld_pose_string_to_json(pose_string)
    master_poses = np.asarray(
        [pose_json[key]["extrinsic"] for key in sorted(pose_json, key=int)],
        dtype=np.float32,
    )
    poses = _interpolate_camera_poses(master_poses, camera_frames)[:int(frame_num)]
    template = np.load(Path(intrinsics_path).expanduser().resolve())
    if template.ndim != 2 or template.shape[1] != 4 or len(template) == 0:
        raise ValueError("LingBot intrinsics template must have shape [N, 4]")
    intrinsics = np.repeat(template[:1].astype(np.float32), int(frame_num), axis=0)
    _atomic_save_npy(poses_path, poses)
    _atomic_save_npy(intrinsics_output, intrinsics)
    temporary_metadata = metadata_output.with_name(
        f".{metadata_output.name}.{os.getpid()}.tmp"
    )
    temporary_metadata.write_text(
        json.dumps(
            {
                "sample_id": sample_id,
                "pose_id": pose_id,
                "pose": pose_string,
                "frame_num": int(frame_num),
                "reference_latents": int(reference_latents),
                "camera_frame_num": camera_frames,
                "source": "WBench manifest pose_actions",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_metadata, metadata_output)
    return destination
