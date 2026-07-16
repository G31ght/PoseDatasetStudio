"""Workspace-level selection of the pose keypoints that matter for review."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..domain.annotations import COCO17_KEYPOINTS, FrameAnnotation
from .import_service import DatasetWorkspace


TORSO_PRIMARY_KEYPOINTS = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
)

PRESET_KEYPOINTS: dict[str, tuple[str, ...]] = {
    "躯干主体": TORSO_PRIMARY_KEYPOINTS,
    "全身 COCO-17": COCO17_KEYPOINTS,
}
CUSTOM_PRESET = "自定义"


@dataclass(frozen=True)
class KeypointSettings:
    """The immutable keypoint scope used by one workspace or review batch."""

    selected_keypoints: tuple[str, ...] = TORSO_PRIMARY_KEYPOINTS
    preset: str = "躯干主体"

    def __post_init__(self) -> None:
        normalized = normalize_keypoints(self.selected_keypoints)
        if not normalized:
            raise ValueError("At least one keypoint must be selected")
        object.__setattr__(self, "selected_keypoints", normalized)
        inferred = preset_for(normalized)
        if self.preset not in PRESET_KEYPOINTS or PRESET_KEYPOINTS.get(self.preset) != normalized:
            object.__setattr__(self, "preset", inferred or CUSTOM_PRESET)


class KeypointSettingsService:
    """Persist a small setting file instead of repeatedly inspecting workspace data."""

    FILE_NAME = "keypoint_settings.json"

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    @property
    def path(self) -> Path:
        return self.workspace.root / self.FILE_NAME

    def load(self) -> KeypointSettings:
        if not self.path.is_file():
            return KeypointSettings()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("settings must be a JSON object")
            raw_selected = payload.get("selected_keypoints", TORSO_PRIMARY_KEYPOINTS)
            if not isinstance(raw_selected, list):
                raise ValueError("selected_keypoints must be a list")
            return KeypointSettings(tuple(str(name) for name in raw_selected), str(payload.get("preset", CUSTOM_PRESET)))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid keypoint settings: {self.path} ({exc})") from exc

    def save(self, selected_keypoints: Iterable[str], *, preset: str | None = None) -> KeypointSettings:
        selected = normalize_keypoints(selected_keypoints)
        settings = KeypointSettings(selected, preset or preset_for(selected) or CUSTOM_PRESET)
        payload = {
            "schema_version": 1,
            "preset": settings.preset,
            "selected_keypoints": list(settings.selected_keypoints),
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return settings


def normalize_keypoints(keypoints: Iterable[str]) -> tuple[str, ...]:
    """Use the canonical COCO order and reject misspelled or duplicate names."""
    requested = tuple(keypoints)
    unknown = set(requested).difference(COCO17_KEYPOINTS)
    if unknown:
        raise ValueError(f"Unknown COCO-17 keypoints: {sorted(unknown)}")
    requested_set = set(requested)
    return tuple(name for name in COCO17_KEYPOINTS if name in requested_set)


def preset_for(selected_keypoints: Iterable[str]) -> str | None:
    selected = normalize_keypoints(selected_keypoints)
    return next((name for name, points in PRESET_KEYPOINTS.items() if points == selected), None)


def filter_annotation(annotation: FrameAnnotation, selected_keypoints: Iterable[str]) -> FrameAnnotation:
    """Return a display/review view without changing the stored full history."""
    selected = set(normalize_keypoints(selected_keypoints))
    return FrameAnnotation(
        frame_id=annotation.frame_id,
        image_path=annotation.image_path,
        bbox=annotation.bbox,
        points={name: point for name, point in annotation.points.items() if name in selected},
        status=annotation.status,
        person_index=annotation.person_index,
        reason=annotation.reason,
    )
