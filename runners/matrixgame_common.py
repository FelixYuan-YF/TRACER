"""Shared Matrix sample metadata and manifest path resolution."""
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class MatrixSample:
    sample_id: str
    prompt: str
    image_path: str
    action_path: str | None
    navigation_actions: tuple[str, ...] | None = None
    mouse_magnitude: float = 0.1

def resolve(base, path):
    value = Path(path).expanduser()
    return str((value if value.is_absolute() else Path(base) / value).resolve())
