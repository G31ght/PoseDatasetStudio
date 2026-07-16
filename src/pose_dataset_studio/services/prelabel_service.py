"""Local YOLO pose prelabelling with continuous primary-person selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence
from uuid import uuid4

import cv2
import numpy as np

from ..domain.annotations import (
    COCO17_KEYPOINTS,
    AnnotationRevision,
    AnnotationStatus,
    FrameAnnotation,
    Keypoint,
    RevisionKind,
    Visibility,
)
from ..storage.repository import FrameRecord
from .import_service import DatasetWorkspace
from .keypoint_settings_service import TORSO_PRIMARY_KEYPOINTS


@dataclass(frozen=True)
class PoseCandidate:
    person_index: int
    bbox: tuple[float, float, float, float]
    points: Mapping[str, Keypoint]
    score: float

    @property
    def center(self) -> tuple[float, float]:
        return self.bbox[0], self.bbox[1]

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2]) * max(0.0, self.bbox[3])


class PrimaryPersonSelector:
    """Prefer the largest first detection, then maintain a continuous person lock."""

    def __init__(self) -> None:
        self._previous: PoseCandidate | None = None

    def reset(self) -> None:
        self._previous = None

    def restore(self, annotation: FrameAnnotation) -> None:
        """Restore the most recent selected person when a source resumes."""
        if annotation.bbox is not None:
            self._previous = PoseCandidate(
                annotation.person_index,
                annotation.bbox,
                annotation.points,
                1.0,
            )

    def select(self, candidates: Sequence[PoseCandidate]) -> PoseCandidate | None:
        if not candidates:
            return None
        if self._previous is None:
            selected = max(candidates, key=lambda candidate: (candidate.area, candidate.score))
        else:
            previous = self._previous
            selected = max(candidates, key=lambda candidate: self._continuity_score(previous, candidate))
        self._previous = selected
        return selected

    @staticmethod
    def _continuity_score(previous: PoseCandidate, candidate: PoseCandidate) -> float:
        dx = candidate.center[0] - previous.center[0]
        dy = candidate.center[1] - previous.center[1]
        distance = (dx * dx + dy * dy) ** 0.5
        previous_scale = max(previous.area, 1e-6) ** 0.5
        candidate_scale = max(candidate.area, 1e-6) ** 0.5
        scale_change = abs(np.log(candidate_scale / previous_scale))
        return candidate.score + 1.0 - 2.0 * distance - 0.35 * scale_change


class LocalYoloPrelabeler:
    """Run a user-selected local YOLO pose model and append prelabel revisions."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        confidence: float = 0.20,
        keypoint_confidence: float = 0.20,
        image_size: int = 1280,
        keypoint_names: Sequence[str] = TORSO_PRIMARY_KEYPOINTS,
        model=None,
    ) -> None:
        self.confidence = max(0.01, min(0.99, float(confidence)))
        self.keypoint_confidence = max(0.0, min(0.99, float(keypoint_confidence)))
        self.image_size = max(160, int(image_size))
        unknown_keypoints = set(keypoint_names).difference(COCO17_KEYPOINTS)
        if unknown_keypoints:
            raise ValueError(f"Unknown COCO-17 keypoints: {sorted(unknown_keypoints)}")
        if not keypoint_names:
            raise ValueError("At least one keypoint must be selected")
        self.keypoint_names = frozenset(keypoint_names)
        self.model_path = Path(model_path).expanduser().resolve() if model_path is not None else None
        if model is None:
            if self.model_path is None or not self.model_path.is_file():
                raise ValueError("A local YOLO pose model file is required")
            try:
                import ultralytics
                from ultralytics import YOLO
            except Exception as exc:  # pragma: no cover - optional runtime dependency
                raise RuntimeError("ultralytics is required for YOLO prelabelling") from exc
            _validate_model_compatibility(self.model_path, ultralytics.__version__)
            model = YOLO(str(self.model_path))
        self._model = model
        self._selector = PrimaryPersonSelector()

    @property
    def author(self) -> str:
        return self.model_path.name if self.model_path is not None else "local-yolo-pose"

    def prelabel_source(
        self,
        workspace: DatasetWorkspace,
        source_id: str,
        *,
        skip_existing: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[AnnotationRevision]:
        frames = workspace.repository.frames_for_source(source_id)
        if not frames:
            raise ValueError(f"No frames found for source: {source_id}")
        self._selector.reset()
        labels_dir = workspace.prelabels_dir / source_id
        labels_dir.mkdir(parents=True, exist_ok=True)
        revisions: list[AnnotationRevision] = []
        total = len(frames)
        completed = 0
        if progress_callback is not None:
            progress_callback(completed, total)
        for frame in frames:
            existing = workspace.repository.latest_revision(frame.frame_id, RevisionKind.PRELABEL)
            if skip_existing and existing is not None:
                self._selector.restore(existing.annotation)
                completed += 1
                _report_progress(progress_callback, completed, total)
                continue
            annotation = self.prelabel_frame(frame)
            revision = AnnotationRevision(
                revision_id=uuid4().hex,
                kind=RevisionKind.PRELABEL,
                annotation=annotation,
                author=self.author,
            )
            workspace.repository.append_revision(revision)
            (labels_dir / f"{frame.frame_id}.txt").write_text(
                annotation.yolo_line() if annotation.bbox is not None else "", encoding="utf-8"
            )
            revisions.append(revision)
            completed += 1
            _report_progress(progress_callback, completed, total)
        return revisions

    def prelabel_frame(self, frame: FrameRecord) -> FrameAnnotation:
        image = cv2.imread(frame.image_path)
        if image is None:
            return FrameAnnotation(
                frame_id=frame.frame_id,
                image_path=frame.image_path,
                bbox=None,
                status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                reason="could not read image",
            )
        candidates = self._infer_candidates(image)
        selected = self._selector.select(candidates)
        if selected is None:
            return FrameAnnotation(
                frame_id=frame.frame_id,
                image_path=frame.image_path,
                bbox=None,
                status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                reason="YOLO pose did not detect a usable person",
            )
        return FrameAnnotation(
            frame_id=frame.frame_id,
            image_path=frame.image_path,
            bbox=selected.bbox,
            points=selected.points,
            status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
            person_index=selected.person_index,
            reason=f"YOLO prelabel; confidence={selected.score:.3f}",
        )

    def _infer_candidates(self, image: np.ndarray) -> list[PoseCandidate]:
        results = self._model.predict(source=image, conf=self.confidence, imgsz=self.image_size, verbose=False)
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)
        xywhn = _as_array(getattr(boxes, "xywhn", None))
        scores = _as_array(getattr(boxes, "conf", None))
        xyn = _as_array(getattr(keypoints, "xyn", None))
        point_scores = _as_array(getattr(keypoints, "conf", None))
        if xywhn is None or xyn is None:
            return []
        candidates: list[PoseCandidate] = []
        for index, bbox_values in enumerate(xywhn):
            if index >= len(xyn) or len(bbox_values) < 4:
                continue
            bbox = tuple(float(np.clip(value, 0.0, 1.0)) for value in bbox_values[:4])
            score = float(scores[index]) if scores is not None and index < len(scores) else 1.0
            points: dict[str, Keypoint] = {}
            for point_index, point_name in enumerate(COCO17_KEYPOINTS):
                if point_name not in self.keypoint_names:
                    continue
                if point_index >= len(xyn[index]):
                    break
                x, y = (float(value) for value in xyn[index][point_index][:2])
                point_score = (
                    float(point_scores[index][point_index])
                    if point_scores is not None and index < len(point_scores) and point_index < len(point_scores[index])
                    else 1.0
                )
                if point_score >= self.keypoint_confidence and (x > 0.0 or y > 0.0):
                    points[point_name] = Keypoint(
                        x=float(np.clip(x, 0.0, 1.0)),
                        y=float(np.clip(y, 0.0, 1.0)),
                        visibility=Visibility.VISIBLE,
                        reason=f"YOLO keypoint confidence={point_score:.3f}",
                    )
            candidates.append(PoseCandidate(index, bbox, points, score))
        return candidates


def _as_array(value) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _validate_model_compatibility(model_path: Path, ultralytics_version: str) -> None:
    """Fail early with an actionable message before deserializing YOLO26 weights."""
    if not model_path.name.lower().startswith("yolo26"):
        return
    version = tuple(int(part) for part in ultralytics_version.split(".")[:3])
    if version < (8, 4, 80):
        raise RuntimeError(
            f"{model_path.name} requires ultralytics >= 8.4.80; found {ultralytics_version}. "
            "Create the project .venv and install dependencies from pyproject.toml."
        )


def _report_progress(callback: Callable[[int, int], None] | None, completed: int, total: int) -> None:
    """Update long-running UI work without emitting a signal for every single frame."""
    if callback is not None and (completed == total or completed % 5 == 0):
        callback(completed, total)
