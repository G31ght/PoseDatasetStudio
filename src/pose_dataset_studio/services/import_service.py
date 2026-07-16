"""Import locally supplied media into a reproducible dataset workspace."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from uuid import uuid4

import cv2

from ..storage.repository import DatasetRepository, FrameRecord, SourceRecord

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class DatasetWorkspace:
    """File layout and import API for an independent local annotation workspace."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.frames_dir = self.root / "frames"
        self.prelabels_dir = self.root / "prelabels"
        self.yolo_review_dir = self.root / "yolo_precheck"
        self.review_dir = self.root / "review_batches"
        self.human_review_dir = self.root / "human_review"
        self.inbox_dir = self.root / "inbox"
        self.exports_dir = self.root / "exports"
        self.final_review_dir = self.exports_dir / "final_review"
        for directory in (
            self.frames_dir,
            self.prelabels_dir,
            self.yolo_review_dir,
            self.review_dir,
            self.human_review_dir,
            self.inbox_dir,
            self.exports_dir,
            self.final_review_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.repository = DatasetRepository(self.root / "state.sqlite3")

    def import_image_folder(self, folder: str | Path, *, display_name: str | None = None) -> SourceRecord:
        source_path = Path(folder).expanduser().resolve()
        if not source_path.is_dir():
            raise ValueError(f"Image folder does not exist: {source_path}")
        images = sorted(path for path in source_path.iterdir() if path.suffix.lower() in _IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"No supported images in: {source_path}")
        source = self._new_source(source_path, "image_folder", display_name or source_path.name)
        self.repository.add_source(source)
        output_dir = self.frames_dir / source.source_id
        output_dir.mkdir(parents=True, exist_ok=False)
        for index, image_path in enumerate(images):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            frame_id = f"{source.source_id}_{index:06d}"
            target = output_dir / f"{frame_id}{image_path.suffix.lower()}"
            shutil.copy2(image_path, target)
            height, width = image.shape[:2]
            self.repository.add_frame(FrameRecord(frame_id, source.source_id, str(target), None, width, height))
        return source

    def import_video(self, video_path: str | Path, *, display_name: str | None = None) -> SourceRecord:
        source_path = Path(video_path).expanduser().resolve()
        if not source_path.is_file():
            raise ValueError(f"Video does not exist: {source_path}")
        capture = cv2.VideoCapture(str(source_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video: {source_path}")
        finally:
            capture.release()
        source = self._new_source(source_path, "video", display_name or source_path.stem)
        self.repository.add_source(source)
        return source

    def extract_video_frames(
        self,
        source_id: str,
        *,
        sample_fps: float = 2.0,
        start_ms: int = 0,
        end_ms: int | None = None,
        jpeg_quality: int = 95,
    ) -> list[FrameRecord]:
        source = self.repository.source(source_id)
        if source is None or source.source_kind != "video":
            raise ValueError(f"Unknown video source: {source_id}")
        if self.repository.frames_for_source(source_id):
            raise ValueError("Frames already exist for this source; create a new source to extract again")
        if sample_fps <= 0:
            raise ValueError("sample_fps must be positive")

        capture = cv2.VideoCapture(source.source_path)
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source.source_path}")
        native_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, round(native_fps / sample_fps))
        start_frame = max(0, int(start_ms / 1000.0 * native_fps))
        end_frame = int(end_ms / 1000.0 * native_fps) if end_ms is not None else None
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        output_dir = self.frames_dir / source.source_id
        output_dir.mkdir(parents=True, exist_ok=False)

        records: list[FrameRecord] = []
        current_frame = start_frame
        exported = 0
        try:
            while end_frame is None or current_frame <= end_frame:
                ok, image = capture.read()
                if not ok:
                    break
                if (current_frame - start_frame) % frame_interval == 0:
                    timestamp_ms = int(round(current_frame / native_fps * 1000))
                    frame_id = f"{source.source_id}_{timestamp_ms:010d}"
                    image_path = output_dir / f"{frame_id}.jpg"
                    if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]):
                        raise RuntimeError(f"Could not write frame: {image_path}")
                    height, width = image.shape[:2]
                    record = FrameRecord(frame_id, source.source_id, str(image_path), timestamp_ms, width, height)
                    self.repository.add_frame(record)
                    records.append(record)
                    exported += 1
                current_frame += 1
        finally:
            capture.release()
        if exported == 0:
            output_dir.rmdir()
            raise ValueError("No frames extracted for the requested range")
        return records

    def _new_source(self, source_path: Path, source_kind: str, display_name: str) -> SourceRecord:
        base = _slugify(display_name) or source_kind
        source_id = f"{base}-{uuid4().hex[:8]}"
        return SourceRecord(source_id, str(source_path), source_kind, display_name)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
