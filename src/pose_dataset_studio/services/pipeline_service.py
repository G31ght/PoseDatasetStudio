"""Repeatable local pipeline from inbox video to Skill-ready pose-review batches."""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..domain.annotations import RevisionKind
from ..domain.serialization import annotation_to_dict
from .import_service import DatasetWorkspace
from .keypoint_settings_service import KeypointSettingsService
from .prelabel_service import LocalYoloPrelabeler
from .review_batch_service import ReviewBatch, ReviewBatchBuilder

_VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class PipelineResult:
    source_id: str
    frames: int
    prelabels_created: int
    yolo_package: Path
    review_batches: tuple[ReviewBatch, ...]


class DatasetPipeline:
    """Build the local stages without sending media or labels to any remote service."""

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    def process_video(
        self,
        video_path: str | Path,
        *,
        model_path: str | Path,
        sample_fps: float = 2.0,
        batch_size: int = 24,
        minimum_difference: float = 4.0,
        progress_callback: Callable[[str, int, int], None] | None = None,
        batch_ready_callback: Callable[[ReviewBatch], None] | None = None,
    ) -> PipelineResult:
        selected_keypoints = KeypointSettingsService(self.workspace).load().selected_keypoints
        source = self.workspace.repository.source_for_path(video_path)
        if source is None:
            _report_progress(progress_callback, "导入视频", 0, 0)
            source = self.workspace.import_video(video_path)
        frames = self.workspace.repository.frames_for_source(source.source_id)
        if not frames:
            _report_progress(progress_callback, "抽取视频帧", 0, 0)
            frames = self.workspace.extract_video_frames(source.source_id, sample_fps=sample_fps)

        batch_builder = ReviewBatchBuilder(self.workspace, selected_keypoints=selected_keypoints)
        batches: list[ReviewBatch] = []
        last_published_group = -1

        def publish_ready_batches(*, include_partial: bool) -> None:
            created = batch_builder.create_pending(
                source.source_id,
                batch_size=batch_size,
                minimum_difference=minimum_difference,
                include_partial=include_partial,
            )
            batches.extend(created)
            for batch in created:
                if batch_ready_callback is not None:
                    batch_ready_callback(batch)

        def on_prelabel_progress(completed: int, total: int) -> None:
            nonlocal last_published_group
            _report_progress(progress_callback, "YOLO 预标注", completed, total)
            published_group = completed // batch_size
            if completed and published_group > last_published_group:
                _report_progress(progress_callback, "发布 Codex 审核批次", completed, total)
                publish_ready_batches(include_partial=False)
                last_published_group = published_group

        missing_prelabels = [
            frame
            for frame in frames
            if self.workspace.repository.latest_revision(frame.frame_id, RevisionKind.PRELABEL) is None
        ]
        if missing_prelabels:
            revisions = LocalYoloPrelabeler(model_path, keypoint_names=selected_keypoints).prelabel_source(
                self.workspace,
                source.source_id,
                skip_existing=True,
                progress_callback=on_prelabel_progress,
            )
        else:
            revisions = []

        _report_progress(progress_callback, "发布最后的 Codex 审核批次", 0, 0)
        publish_ready_batches(include_partial=True)
        _report_progress(progress_callback, "生成 YOLO 预检查包", 0, 0)
        yolo_package = YoloPrecheckPackageBuilder(self.workspace).create(
            source.source_id, selected_keypoints=selected_keypoints
        )
        (self.workspace.yolo_review_dir / source.source_id / ".skill_ready").touch()
        return PipelineResult(source.source_id, len(frames), len(revisions), yolo_package, tuple(batches))

    def process_inbox(
        self,
        *,
        model_path: str | Path,
        sample_fps: float = 2.0,
        batch_size: int = 24,
        minimum_difference: float = 4.0,
        min_age_seconds: float = 0.0,
        progress_callback: Callable[[str, int, int], None] | None = None,
        batch_ready_callback: Callable[[ReviewBatch], None] | None = None,
    ) -> list[PipelineResult]:
        if min_age_seconds < 0:
            raise ValueError("min_age_seconds must not be negative")
        now = time.time()
        videos = sorted(
            path
            for path in self.workspace.inbox_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in _VIDEO_SUFFIXES
            and now - path.stat().st_mtime >= min_age_seconds
        )
        new_videos = [video for video in videos if not self._has_completed_skill_package(video)]
        results: list[PipelineResult] = []
        for video in new_videos:
            result = self.process_video(
                video,
                model_path=model_path,
                sample_fps=sample_fps,
                batch_size=batch_size,
                minimum_difference=minimum_difference,
                progress_callback=progress_callback,
                batch_ready_callback=batch_ready_callback,
            )
            results.append(result)
            self._remove_completed_inbox_video(video)
        return results

    def _remove_completed_inbox_video(self, video_path: Path) -> None:
        """Delete only a successfully processed direct inbox file; all extracted frames remain."""
        try:
            video_path.resolve().relative_to(self.workspace.inbox_dir.resolve())
        except ValueError:
            return
        if video_path.is_file():
            video_path.unlink()

    def _has_completed_skill_package(self, video_path: Path) -> bool:
        source = self.workspace.repository.source_for_path(video_path)
        return (
            source is not None
            and (self.workspace.yolo_review_dir / source.source_id / ".skill_ready").is_file()
            and not self._has_pending_miss_recovery(source.source_id)
        )

    def _has_pending_miss_recovery(self, source_id: str) -> bool:
        """Revisit only old YOLO misses that have never been queued or decided."""
        queued: set[str] = set()
        for manifest_path in self.workspace.review_dir.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if manifest.get("source_id") == source_id:
                queued.update(str(frame.get("frame_id")) for frame in manifest.get("frames", []))
        for frame in self.workspace.repository.frames_for_source(source_id):
            prelabel = self.workspace.repository.latest_revision(frame.frame_id, RevisionKind.PRELABEL)
            if prelabel is None or prelabel.annotation.bbox is not None or frame.frame_id in queued:
                continue
            if self.workspace.repository.latest_revision(frame.frame_id, RevisionKind.CODEX_PROPOSAL) is None:
                return True
        return False


class YoloPrecheckPackageBuilder:
    """Create an inspectable first-stage package from sampled frames and YOLO labels."""

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    def create(self, source_id: str, *, selected_keypoints: tuple[str, ...] | None = None) -> Path:
        directory = self.workspace.yolo_review_dir / source_id
        images_dir = directory / "images"
        labels_dir = directory / "prelabels"
        directory.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(exist_ok=True)
        labels_dir.mkdir(exist_ok=True)
        frames_payload = []
        for frame in self.workspace.repository.frames_for_source(source_id):
            revision = self.workspace.repository.latest_revision(frame.frame_id, RevisionKind.PRELABEL)
            if revision is None or revision.annotation.bbox is None:
                continue
            image_target = images_dir / Path(frame.image_path).name
            if not image_target.exists():
                _link_or_copy(Path(frame.image_path), image_target)
            label_source = self.workspace.prelabels_dir / source_id / f"{frame.frame_id}.txt"
            if label_source.is_file():
                label_target = labels_dir / label_source.name
                if not label_target.exists():
                    _link_or_copy(label_source, label_target)
            frames_payload.append(
                {
                    "frame_id": frame.frame_id,
                    "image": str(Path("images") / image_target.name),
                    "timestamp_ms": frame.timestamp_ms,
                    "prelabel_revision_id": revision.revision_id if revision is not None else None,
                    "prelabel": annotation_to_dict(revision.annotation) if revision is not None else None,
                }
            )
        payload = {
            "schema_version": 1,
            "stage": "yolo_precheck",
            "source_id": source_id,
            "coordinate_space": "normalized_0_1",
            "keypoint_schema": "coco17",
            "selected_keypoints": list(
                selected_keypoints or KeypointSettingsService(self.workspace).load().selected_keypoints
            ),
            "frames": frames_payload,
        }
        (directory / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _report_progress(
    callback: Callable[[str, int, int], None] | None, stage: str, completed: int, total: int
) -> None:
    if callback is not None:
        callback(stage, completed, total)
