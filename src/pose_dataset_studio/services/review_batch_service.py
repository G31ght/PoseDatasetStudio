"""Prepare locally stored pose frames for Codex-assisted and human review."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from ..domain.annotations import RevisionKind
from ..domain.serialization import annotation_to_dict
from ..storage.repository import FrameRecord
from .import_service import DatasetWorkspace
from .keypoint_settings_service import KeypointSettingsService, normalize_keypoints


@dataclass(frozen=True)
class ReviewBatch:
    batch_id: str
    directory: Path
    frame_ids: tuple[str, ...]
    review_mode: str = "yolo_prelabel"


class ReviewBatchBuilder:
    """Build portable review batches without modifying source images or prelabels."""

    STANDARD_REVIEW = "yolo_prelabel"
    MISS_RECOVERY_REVIEW = "yolo_miss_recovery"

    def __init__(self, workspace: DatasetWorkspace, *, selected_keypoints: tuple[str, ...] | None = None) -> None:
        self.workspace = workspace
        self.selected_keypoints = (
            normalize_keypoints(selected_keypoints)
            if selected_keypoints is not None
            else KeypointSettingsService(workspace).load().selected_keypoints
        )

    def create(
        self,
        source_id: str,
        *,
        batch_size: int = 24,
        minimum_difference: float = 4.0,
        thumbnail_width: int = 240,
    ) -> list[ReviewBatch]:
        batches: list[ReviewBatch] = []
        for review_mode, frames in self._prelabel_frames_by_mode(source_id).items():
            if frames:
                selected = self._select_diverse_frames(frames, minimum_difference)
                batches.extend(self._create_batches(source_id, selected, batch_size, thumbnail_width, review_mode))
        return batches

    def create_pending(
        self,
        source_id: str,
        *,
        batch_size: int = 24,
        minimum_difference: float = 4.0,
        include_partial: bool = False,
        thumbnail_width: int = 240,
    ) -> list[ReviewBatch]:
        """Publish newly prelabelled frames as soon as a complete Skill batch is ready."""
        queued = self._queued_frame_ids(source_id)
        batches: list[ReviewBatch] = []
        for review_mode, frames in self._prelabel_frames_by_mode(source_id).items():
            pending = [frame for frame in frames if frame.frame_id not in queued]
            selected = self._select_diverse_frames(pending, minimum_difference) if pending else []
            if not include_partial:
                selected = selected[:len(selected) // batch_size * batch_size]
            batches.extend(self._create_batches(source_id, selected, batch_size, thumbnail_width, review_mode))
        return batches

    def _prelabel_frames_by_mode(self, source_id: str) -> dict[str, list[FrameRecord]]:
        """Keep ordinary prelabels and YOLO misses separate for different Codex instructions."""
        groups = {self.STANDARD_REVIEW: [], self.MISS_RECOVERY_REVIEW: []}
        for frame in self.workspace.repository.frames_for_source(source_id):
            revision = self.workspace.repository.latest_revision(frame.frame_id, RevisionKind.PRELABEL)
            if revision is None or self.workspace.repository.latest_revision(
                frame.frame_id, RevisionKind.CODEX_PROPOSAL
            ) is not None:
                continue
            review_mode = self.STANDARD_REVIEW if revision.annotation.bbox is not None else self.MISS_RECOVERY_REVIEW
            groups[review_mode].append(frame)
        return groups

    def _create_batches(
        self,
        source_id: str,
        selected: list[FrameRecord],
        batch_size: int,
        thumbnail_width: int,
        review_mode: str,
    ) -> list[ReviewBatch]:
        if not 1 <= batch_size <= 24:
            raise ValueError("batch_size must be in 1..24 so one Skill review stays visually reliable")
        batches: list[ReviewBatch] = []
        batch_number = self._existing_batch_count(source_id) + 1
        for offset in range(0, len(selected), batch_size):
            batch_frames = selected[offset:offset + batch_size]
            mode_prefix = "miss-review" if review_mode == self.MISS_RECOVERY_REVIEW else "review"
            batch_id = f"{source_id}-{mode_prefix}-{batch_number:03d}-{uuid4().hex[:6]}"
            batch_number += 1
            directory = self.workspace.review_dir / batch_id
            images_dir = directory / "images"
            prelabels_dir = directory / "prelabels"
            images_dir.mkdir(parents=True, exist_ok=False)
            prelabels_dir.mkdir()
            manifest_frames = []
            copied_paths = []
            for frame in batch_frames:
                target = images_dir / Path(frame.image_path).name
                _link_or_copy(Path(frame.image_path), target)
                copied_paths.append(target)
                revision = self.workspace.repository.latest_revision(frame.frame_id, RevisionKind.PRELABEL)
                label_path = self.workspace.prelabels_dir / source_id / f"{frame.frame_id}.txt"
                if label_path.is_file():
                    _link_or_copy(label_path, prelabels_dir / label_path.name)
                payload = annotation_to_dict(revision.annotation) if revision is not None else None
                manifest_frames.append(
                    {
                        "frame_id": frame.frame_id,
                        "image": str(Path("images") / target.name),
                        "source_image": frame.image_path,
                        "timestamp_ms": frame.timestamp_ms,
                        "prelabel_revision_id": revision.revision_id if revision is not None else None,
                        "prelabel": payload,
                    }
                )
            manifest = {
                "schema_version": 1,
                "batch_id": batch_id,
                "coordinate_space": "normalized_0_1",
                "keypoint_schema": "coco17",
                "selected_keypoints": list(self.selected_keypoints),
                "source_id": source_id,
                "review_mode": review_mode,
                "yolo_status": "no_person_detected" if review_mode == self.MISS_RECOVERY_REVIEW else "person_detected",
                "frames": manifest_frames,
            }
            (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            _write_contact_sheet(copied_paths, directory / "contact_sheet.jpg", thumbnail_width)
            batches.append(ReviewBatch(batch_id, directory, tuple(frame.frame_id for frame in batch_frames), review_mode))
        return batches

    def _queued_frame_ids(self, source_id: str) -> set[str]:
        frame_ids: set[str] = set()
        for manifest_path in self.workspace.review_dir.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if manifest.get("source_id") == source_id:
                frame_ids.update(frame["frame_id"] for frame in manifest.get("frames", []))
        return frame_ids

    def _existing_batch_count(self, source_id: str) -> int:
        return sum(
            1
            for manifest_path in self.workspace.review_dir.glob("*/manifest.json")
            if _manifest_is_for_source(manifest_path, source_id)
        )

    @staticmethod
    def _select_diverse_frames(frames: list[FrameRecord], minimum_difference: float) -> list[FrameRecord]:
        selected: list[FrameRecord] = []
        previous: np.ndarray | None = None
        for frame in frames:
            image = cv2.imread(frame.image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            fingerprint = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
            difference = float(cv2.absdiff(fingerprint, previous).mean()) if previous is not None else float("inf")
            if difference >= minimum_difference:
                selected.append(frame)
                previous = fingerprint
        return selected or frames[:1]


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _manifest_is_for_source(path: Path, source_id: str) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("source_id") == source_id
    except (OSError, json.JSONDecodeError):
        return False


def _write_contact_sheet(images: list[Path], output_path: Path, thumbnail_width: int) -> None:
    tiles: list[np.ndarray] = []
    tile_height = int(thumbnail_width * 0.75)
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        scale = min(thumbnail_width / width, tile_height / height)
        resized = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        tile = np.full((tile_height + 26, thumbnail_width, 3), 28, dtype=np.uint8)
        y = (tile_height - resized.shape[0]) // 2
        x = (thumbnail_width - resized.shape[1]) // 2
        tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2.putText(tile, image_path.stem[-24:], (8, tile_height + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        raise ValueError("Could not build contact sheet without readable images")
    columns = 4
    rows = (len(tiles) + columns - 1) // columns
    blank = np.full_like(tiles[0], 28)
    grid_rows = []
    for row in range(rows):
        row_tiles = tiles[row * columns:(row + 1) * columns]
        row_tiles.extend([blank] * (columns - len(row_tiles)))
        grid_rows.append(np.hstack(row_tiles))
    cv2.imwrite(str(output_path), np.vstack(grid_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
