"""Persist final human decisions made from a human-review package."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from ..domain.annotations import AnnotationRevision, AnnotationStatus, FrameAnnotation, Keypoint, RevisionKind
from ..domain.serialization import annotation_to_dict, revision_from_dict, revision_to_dict
from .import_service import DatasetWorkspace
from .keypoint_settings_service import KeypointSettingsService


@dataclass(frozen=True)
class HumanDecisionResult:
    revision_id: str
    annotation: FrameAnnotation
    final_directory: Path
    package_completed: bool


@dataclass(frozen=True)
class HumanHistoryItem:
    """One retained undo snapshot, separate from the final training export."""

    frame_id: str
    status: AnnotationStatus
    reason: str | None
    completed_at: datetime
    history_path: Path


@dataclass(frozen=True)
class HumanUndoResult:
    frame_id: str
    package_directory: Path


class HumanReviewService:
    """Save a final decision while preserving both YOLO and Codex revisions."""

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    def save(
        self,
        package_directory: str | Path,
        frame_id: str,
        *,
        decision: str,
        point_overrides: dict[str, Keypoint] | None = None,
        reason: str | None = None,
    ) -> HumanDecisionResult:
        package_directory = Path(package_directory).expanduser().resolve()
        manifest_path = package_directory / "manifest.json"
        manifest = _load_manifest(manifest_path)
        frame = next((item for item in manifest.get("frames", []) if item.get("frame_id") == frame_id), None)
        if frame is None:
            raise ValueError(f"Frame does not belong to this human-review package: {frame_id}")
        if frame.get("review_mode") == "yolo_miss_recovery" and decision == "keep_prelabel":
            raise ValueError("YOLO miss-recovery frames have no YOLO label to keep; accept or adjust the Codex proposal")

        parent_id = frame.get("prelabel_revision_id")
        if decision == "manual":
            parent_id = (
                frame.get("human_final_revision_id")
                or frame.get("codex_proposal_revision_id")
                or parent_id
            )
        elif decision == "accept_proposal":
            parent_id = frame.get("codex_proposal_revision_id") or parent_id
        parent = self.workspace.repository.revision(parent_id) if parent_id else None
        if parent is None:
            raise ValueError(f"Frame {frame_id} has no revision available for final review")

        if decision == "reject":
            annotation = FrameAnnotation(
                frame_id=parent.annotation.frame_id,
                image_path=parent.annotation.image_path,
                bbox=None,
                points={},
                status=AnnotationStatus.REJECT_FRAME,
                person_index=parent.annotation.person_index,
                reason=reason or "rejected by human reviewer",
            )
        elif decision in {"accept_proposal", "keep_prelabel"}:
            annotation = FrameAnnotation(
                frame_id=parent.annotation.frame_id,
                image_path=parent.annotation.image_path,
                bbox=parent.annotation.bbox,
                points=parent.annotation.points,
                status=AnnotationStatus.ACCEPT,
                person_index=parent.annotation.person_index,
                reason=reason or ("accepted Codex proposal" if decision == "accept_proposal" else "accepted YOLO prelabel"),
            )
        elif decision == "manual":
            points = dict(parent.annotation.points)
            points.update(point_overrides or {})
            annotation = FrameAnnotation(
                frame_id=parent.annotation.frame_id,
                image_path=parent.annotation.image_path,
                bbox=parent.annotation.bbox,
                points=points,
                status=AnnotationStatus.CORRECTED,
                person_index=parent.annotation.person_index,
                reason=reason or "manually adjusted by human reviewer",
            )
        else:
            raise ValueError(f"Unknown human-review decision: {decision}")

        revision = AnnotationRevision(
            revision_id=uuid4().hex,
            kind=RevisionKind.HUMAN_FINAL,
            annotation=annotation,
            author="human-reviewer",
            parent_revision_id=parent.revision_id,
        )
        self.workspace.repository.append_revision(revision)
        final_directory = self._write_final_artifacts(
            frame, revision, selected_keypoints=manifest.get("selected_keypoints")
        )
        self._record_history_snapshot(revision.annotation.frame_id)
        package_completed = self._remove_completed_frame(package_directory, manifest, frame_id)
        return HumanDecisionResult(revision.revision_id, annotation, final_directory, package_completed)

    def promote_existing_final(self, package_directory: str | Path, frame_id: str) -> HumanDecisionResult:
        """Migrate a frame finalized by an older package-based UI into the flat final queue."""
        package_directory = Path(package_directory).expanduser().resolve()
        manifest = _load_manifest(package_directory / "manifest.json")
        frame = next((item for item in manifest.get("frames", []) if item.get("frame_id") == frame_id), None)
        if frame is None or not frame.get("human_final_revision_id"):
            raise ValueError(f"Frame {frame_id} has no existing final decision")
        revision = self.workspace.repository.revision(frame["human_final_revision_id"])
        if revision is None or revision.kind is not RevisionKind.HUMAN_FINAL:
            raise ValueError(f"Frame {frame_id} refers to an unavailable human final revision")
        final_directory = self._write_final_artifacts(
            frame, revision, selected_keypoints=manifest.get("selected_keypoints")
        )
        self._record_history_snapshot(revision.annotation.frame_id)
        package_completed = self._remove_completed_frame(package_directory, manifest, frame_id)
        return HumanDecisionResult(revision.revision_id, revision.annotation, final_directory, package_completed)

    def completed_history(self) -> list[HumanHistoryItem]:
        """Read at most five retained undo snapshots when the user opens history."""
        items: list[HumanHistoryItem] = []
        if not self.history_dir.is_dir():
            return items
        for path in self.history_dir.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                revision = revision_from_dict(payload["revision"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if revision.kind is not RevisionKind.HUMAN_FINAL:
                continue
            items.append(HumanHistoryItem(
                frame_id=revision.annotation.frame_id,
                status=revision.annotation.status,
                reason=revision.annotation.reason,
                completed_at=revision.created_at,
                history_path=path,
            ))
        return sorted(items, key=lambda item: (item.completed_at, item.frame_id), reverse=True)

    @property
    def history_dir(self) -> Path:
        return self.workspace.root / "human_review_history"

    def undo(self, history_path: str | Path) -> HumanUndoResult:
        """Restore one exported final frame to a fresh, single-frame human-review package."""
        history_path = Path(history_path).expanduser().resolve()
        if history_path.parent != self.history_dir.resolve():
            raise ValueError("Can only undo a retained human-review history item")
        try:
            artifact = json.loads(history_path.read_text(encoding="utf-8"))
            revision = revision_from_dict(artifact["revision"])
        except FileNotFoundError as exc:
            raise ValueError("This history item is no longer available") from exc
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid human-review history item: {exc}") from exc
        frame_id = revision.annotation.frame_id
        if revision.kind is not RevisionKind.HUMAN_FINAL:
            raise ValueError(f"History item is not a human final: {frame_id}")
        frame = self.workspace.repository.frame(frame_id)
        if frame is None:
            raise ValueError(f"Missing source frame for completed review: {frame_id}")
        source_image = Path(frame.image_path)
        if not source_image.is_file():
            raise ValueError(f"Missing source image for completed review: {source_image}")
        prelabel = self.workspace.repository.latest_revision(frame_id, RevisionKind.PRELABEL)
        if prelabel is None:
            raise ValueError(f"Missing YOLO prelabel history for completed review: {frame_id}")
        proposal = self.workspace.repository.latest_revision(frame_id, RevisionKind.CODEX_PROPOSAL)
        metadata = artifact.get("metadata") if isinstance(artifact.get("metadata"), dict) else {}
        raw_keypoints = metadata.get("selected_keypoints")
        selected_keypoints = (
            [str(name) for name in raw_keypoints]
            if isinstance(raw_keypoints, list) and raw_keypoints
            else list(KeypointSettingsService(self.workspace).load().selected_keypoints)
        )

        directory = self.workspace.human_review_dir / f"history-{frame_id}-{uuid4().hex[:6]}"
        images_dir = directory / "images"
        images_dir.mkdir(parents=True)
        image_name = source_image.name
        _link_or_copy(source_image, images_dir / image_name)
        manifest = {
            "schema_version": 1,
            "stage": "human_review",
            "source_batch_id": "",
            "coordinate_space": "normalized_0_1",
            "keypoint_schema": "coco17",
            "review_mode": metadata.get("review_mode", "yolo_prelabel"),
            "yolo_status": metadata.get("yolo_status", "person_detected"),
            "selected_keypoints": selected_keypoints,
            "frames": [{
                "frame_id": frame.frame_id,
                "image": str(Path("images") / image_name),
                "source_image": frame.image_path,
                "timestamp_ms": frame.timestamp_ms,
                "prelabel_revision_id": prelabel.revision_id,
                "prelabel": annotation_to_dict(prelabel.annotation),
                "codex_proposal_revision_id": proposal.revision_id if proposal is not None else None,
                "codex_proposal": annotation_to_dict(proposal.annotation) if proposal is not None else None,
                "review_mode": metadata.get("review_mode", "yolo_prelabel"),
                "yolo_status": metadata.get("yolo_status", "person_detected"),
            }],
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self._remove_final_artifacts(frame_id, source_image.suffix)
        history_path.unlink()
        return HumanUndoResult(frame_id=frame_id, package_directory=directory)

    def _record_history_snapshot(self, frame_id: str) -> None:
        """Keep only the latest five explicit undo snapshots; never trim final training exports."""
        artifact_path = self.workspace.final_review_dir / "annotations" / f"{frame_id}.json"
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            revision = revision_from_dict(artifact["revision"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot record human-review history for {frame_id}: {exc}") from exc
        self.history_dir.mkdir(parents=True, exist_ok=True)
        for path in self.history_dir.glob("*.json"):
            try:
                previous = revision_from_dict(json.loads(path.read_text(encoding="utf-8"))["revision"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if previous.annotation.frame_id == frame_id:
                path.unlink()
        history_path = self.history_dir / f"{revision.created_at.strftime('%Y%m%dT%H%M%S%f')}-{revision.revision_id}.json"
        history_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        snapshots = sorted(self.history_dir.glob("*.json"), key=lambda path: path.name)
        for path in snapshots[:-5]:
            path.unlink()

    def _write_final_artifacts(
        self,
        frame: dict,
        revision: AnnotationRevision,
        *,
        selected_keypoints: list[str] | None = None,
    ) -> Path:
        """Materialize only the confirmed result; intermediate review copies are disposable."""
        final_directory = self.workspace.final_review_dir
        annotations_dir = final_directory / "annotations"
        annotations_dir.mkdir(parents=True, exist_ok=True)
        artifact_payload = {
            "revision": revision_to_dict(revision),
            "metadata": {
                "review_mode": frame.get("review_mode", "yolo_prelabel"),
                "yolo_status": frame.get("yolo_status", "person_detected"),
                "selected_keypoints": selected_keypoints or list(
                    KeypointSettingsService(self.workspace).load().selected_keypoints
                ),
            },
        }
        (annotations_dir / f"{revision.annotation.frame_id}.json").write_text(
            json.dumps(artifact_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if revision.annotation.bbox is None:
            rejected_dir = final_directory / "rejected"
            rejected_dir.mkdir(exist_ok=True)
            (rejected_dir / f"{revision.annotation.frame_id}.json").write_text(
                json.dumps(artifact_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            return final_directory

        source_image = Path(frame["source_image"])
        if not source_image.is_file():
            raise ValueError(f"Missing source image for final export: {source_image}")
        images_dir = final_directory / "images"
        labels_dir = final_directory / "labels"
        images_dir.mkdir(exist_ok=True)
        labels_dir.mkdir(exist_ok=True)
        image_target = images_dir / f"{revision.annotation.frame_id}{source_image.suffix.lower()}"
        _link_or_copy(source_image, image_target)
        (labels_dir / f"{revision.annotation.frame_id}.txt").write_text(
            revision.annotation.yolo_line() + "\n", encoding="utf-8"
        )
        return final_directory

    def _remove_final_artifacts(self, frame_id: str, suffix: str) -> None:
        final_directory = self.workspace.final_review_dir
        for path in (
            final_directory / "annotations" / f"{frame_id}.json",
            final_directory / "images" / f"{frame_id}{suffix.lower()}",
            final_directory / "labels" / f"{frame_id}.txt",
            final_directory / "rejected" / f"{frame_id}.json",
        ):
            if path.is_file():
                path.unlink()

    def _remove_completed_frame(self, package_directory: Path, manifest: dict, frame_id: str) -> bool:
        frame = next(item for item in manifest["frames"] if item["frame_id"] == frame_id)
        source_batch_id = str(manifest.get("source_batch_id", ""))
        process_image = (package_directory / frame["image"]).resolve()
        images_dir = (package_directory / "images").resolve()
        if process_image.parent == images_dir and process_image.is_file():
            process_image.unlink()
        if source_batch_id:
            self._remove_review_batch_frame(source_batch_id, frame_id)
        manifest["frames"] = [item for item in manifest["frames"] if item["frame_id"] != frame_id]
        if manifest["frames"]:
            (package_directory / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return False
        shutil.rmtree(package_directory)
        if source_batch_id:
            self._remove_batch_if_no_human_frames_remain(source_batch_id)
        return True

    def _remove_review_batch_frame(self, source_batch_id: str, frame_id: str) -> None:
        """Trim only this completed frame from a shared Codex batch."""
        batch_directory = self.workspace.review_dir / source_batch_id
        manifest_path = batch_directory / "manifest.json"
        if not manifest_path.is_file():
            return
        try:
            batch = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        frame = next((item for item in batch.get("frames", []) if item.get("frame_id") == frame_id), None)
        if frame is None:
            return
        for path in (
            batch_directory / frame.get("image", ""),
            batch_directory / "prelabels" / f"{frame_id}.txt",
            batch_directory / "codex_output" / f"{frame_id}.json",
        ):
            if path.is_file() and _is_direct_child_of_batch(path, batch_directory):
                path.unlink()
        contact_sheet = batch_directory / "contact_sheet.jpg"
        if contact_sheet.is_file():
            contact_sheet.unlink()
        batch["frames"] = [item for item in batch["frames"] if item.get("frame_id") != frame_id]
        manifest_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")

    def _remove_batch_if_no_human_frames_remain(self, source_batch_id: str) -> None:
        for manifest_path in self.workspace.human_review_dir.glob("*/manifest.json"):
            try:
                pending = _load_manifest(manifest_path)
            except ValueError:
                continue
            if pending.get("source_batch_id") == source_batch_id and pending.get("frames"):
                return
        batch_directory = self.workspace.review_dir / source_batch_id
        if batch_directory.is_dir():
            shutil.rmtree(batch_directory)


def _load_manifest(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing human-review manifest: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid human-review manifest: {exc}") from exc
    if payload.get("stage") != "human_review":
        raise ValueError("This is not a human-review package")
    return payload


def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _is_direct_child_of_batch(path: Path, batch_directory: Path) -> bool:
    try:
        path.resolve().relative_to(batch_directory.resolve())
    except ValueError:
        return False
    return True
