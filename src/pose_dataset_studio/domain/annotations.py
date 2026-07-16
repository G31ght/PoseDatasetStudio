"""Versioned, COCO-17 annotation objects independent of any UI or model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Mapping


COCO17_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


class Visibility(int, Enum):
    UNKNOWN = 0
    OCCLUDED = 1
    VISIBLE = 2


class AnnotationStatus(str, Enum):
    ACCEPT = "accept"
    CORRECTED = "corrected"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    REJECT_FRAME = "reject_frame"


class RevisionKind(str, Enum):
    PRELABEL = "prelabel"
    CODEX_PROPOSAL = "codex_proposal"
    HUMAN_FINAL = "human_final"


@dataclass(frozen=True)
class Keypoint:
    """One normalized 2D keypoint in the standard YOLO visibility convention."""

    x: float | None = None
    y: float | None = None
    visibility: Visibility = Visibility.UNKNOWN
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.visibility is Visibility.UNKNOWN:
            if self.x is not None or self.y is not None:
                raise ValueError("Unknown keypoints must not include coordinates")
            return
        if self.x is None or self.y is None:
            raise ValueError("Visible or occluded keypoints require x and y")
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ValueError("Keypoint coordinates must be normalized to 0..1")

    def to_yolo_triplet(self) -> tuple[float, float, int]:
        if self.visibility is Visibility.UNKNOWN:
            return (0.0, 0.0, 0)
        assert self.x is not None and self.y is not None
        return (self.x, self.y, int(self.visibility))


@dataclass(frozen=True)
class FrameAnnotation:
    """One selected primary person in one immutable frame revision."""

    frame_id: str
    image_path: str
    bbox: tuple[float, float, float, float] | None
    points: Mapping[str, Keypoint] = field(default_factory=dict)
    status: AnnotationStatus = AnnotationStatus.NEEDS_HUMAN_REVIEW
    person_index: int = 0
    reason: str | None = None

    def __post_init__(self) -> None:
        unknown = set(self.points) - set(COCO17_KEYPOINTS)
        if unknown:
            raise ValueError(f"Unknown COCO-17 keypoints: {sorted(unknown)}")
        if self.bbox is not None:
            if len(self.bbox) != 4 or any(not 0.0 <= value <= 1.0 for value in self.bbox):
                raise ValueError("Bounding box must use normalized x_center/y_center/width/height")

    def point(self, name: str) -> Keypoint:
        if name not in COCO17_KEYPOINTS:
            raise KeyError(name)
        return self.points.get(name, Keypoint())

    def yolo_line(self, class_id: int = 0) -> str:
        if self.bbox is None:
            raise ValueError("A YOLO label requires a bounding box")
        values: list[str] = [str(int(class_id)), *(f"{value:.6f}" for value in self.bbox)]
        for name in COCO17_KEYPOINTS:
            x, y, visibility = self.point(name).to_yolo_triplet()
            values.extend((f"{x:.6f}", f"{y:.6f}", str(visibility)))
        return " ".join(values)


@dataclass(frozen=True)
class AnnotationRevision:
    """Append-only review history; consumers select a revision rather than mutating it."""

    revision_id: str
    kind: RevisionKind
    annotation: FrameAnnotation
    author: str
    parent_revision_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
