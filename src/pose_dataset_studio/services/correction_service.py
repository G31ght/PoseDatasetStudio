"""Import a Skill correction manifest without overwriting the original YOLO prelabels."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from ..domain.annotations import (
    COCO17_KEYPOINTS,
    AnnotationRevision,
    AnnotationStatus,
    FrameAnnotation,
    Keypoint,
    RevisionKind,
    Visibility,
)
from ..domain.serialization import annotation_to_dict, revision_to_dict
from .import_service import DatasetWorkspace
from .keypoint_settings_service import KeypointSettingsService, normalize_keypoints


@dataclass(frozen=True)
class CorrectionImportResult:
    batch_id: str
    imported: int
    human_review_package: Path | None
    auto_rejected: int = 0
    batch_completed: bool = False


class CorrectionManifestImporter:
    """Turn Skill suggestions into append-only ``codex_proposal`` revisions."""

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    def import_file(self, batch_directory: str | Path, corrections_file: str | Path) -> CorrectionImportResult:
        batch_directory = Path(batch_directory).expanduser().resolve()
        corrections_file = Path(corrections_file).expanduser().resolve()
        batch = _load_json(batch_directory / "manifest.json")
        corrections = _load_json(corrections_file)
        batch_id = str(batch.get("batch_id", ""))
        if not batch_id:
            raise ValueError("The review batch manifest is missing batch_id")
        source = corrections.get("source", {})
        if source and source.get("batch_id") not in (None, batch_id):
            raise ValueError("The correction manifest belongs to a different review batch")
        if source and source.get("coordinate_space") not in (None, "normalized_0_1"):
            raise ValueError("Correction coordinates must use normalized_0_1")
        if source and source.get("keypoint_schema") not in (None, "coco17"):
            raise ValueError("Correction manifest must use the COCO-17 schema")

        frames_by_id = {frame["frame_id"]: frame for frame in batch.get("frames", [])}
        # Batches created before selectable keypoints existed remain valid COCO-17 batches.
        selected_keypoints = normalize_keypoints(batch.get("selected_keypoints", COCO17_KEYPOINTS))
        review_mode = str(batch.get("review_mode", "yolo_prelabel"))
        is_miss_recovery = review_mode == "yolo_miss_recovery"
        proposals: list[AnnotationRevision] = []
        seen_frame_ids: set[str] = set()
        for item in corrections.get("frames", []):
            frame_id = item.get("frame_id")
            if frame_id not in frames_by_id:
                raise ValueError(f"Correction refers to a frame outside this batch: {frame_id}")
            if frame_id in seen_frame_ids:
                raise ValueError(f"Correction contains a duplicate frame decision: {frame_id}")
            seen_frame_ids.add(frame_id)
            proposals.append(
                self._proposal_from_item(
                    item, frames_by_id[frame_id], selected_keypoints, allow_new_bbox=is_miss_recovery
                )
            )
        if not proposals:
            raise ValueError("The correction manifest contains no frame decisions")
        if is_miss_recovery and seen_frame_ids != set(frames_by_id):
            raise ValueError("YOLO miss-recovery batches require one decision for every frame")

        for proposal in proposals:
            self.workspace.repository.append_revision(proposal)
        auto_rejected = [
            proposal for proposal in proposals
            if is_miss_recovery and proposal.annotation.status is AnnotationStatus.REJECT_FRAME
        ]
        human_proposals = [proposal for proposal in proposals if proposal not in auto_rejected]
        human_review_package = (
            HumanReviewPackageBuilder(self.workspace).create(
                batch, human_proposals, frame_ids={proposal.annotation.frame_id for proposal in human_proposals}
            )
            if human_proposals
            else None
        )
        for proposal in auto_rejected:
            self._archive_auto_reject(proposal, batch)
            self._remove_review_batch_frame(batch_directory, proposal.annotation.frame_id)
        batch_completed = is_miss_recovery and not _load_json(batch_directory / "manifest.json").get("frames")
        return CorrectionImportResult(
            batch_id, len(proposals), human_review_package, len(auto_rejected), batch_completed
        )

    def _proposal_from_item(
        self,
        item: dict,
        batch_frame: dict,
        selected_keypoints: tuple[str, ...],
        *,
        allow_new_bbox: bool,
    ) -> AnnotationRevision:
        revision_id = batch_frame.get("prelabel_revision_id")
        if not revision_id:
            raise ValueError(f"Frame {batch_frame['frame_id']} has no prelabel revision to review")
        parent = self.workspace.repository.revision(revision_id)
        if parent is None or parent.kind is not RevisionKind.PRELABEL:
            raise ValueError(f"Frame {batch_frame['frame_id']} refers to an unavailable prelabel revision")
        status = AnnotationStatus(item.get("status"))
        raw_points = item.get("points", {})
        if not isinstance(raw_points, dict):
            raise ValueError(f"Frame {batch_frame['frame_id']} has invalid points")
        if status is AnnotationStatus.REJECT_FRAME and raw_points:
            raise ValueError("reject_frame must not provide replacement anatomy")
        raw_bbox = item.get("bbox")
        if allow_new_bbox:
            if status is AnnotationStatus.REJECT_FRAME and raw_bbox is not None:
                raise ValueError("reject_frame must not provide a bounding box")
            if status is not AnnotationStatus.REJECT_FRAME:
                if status is not AnnotationStatus.CORRECTED:
                    raise ValueError("YOLO miss-recovery frames must be corrected or reject_frame")
                if not raw_points:
                    raise ValueError("YOLO miss-recovery corrections must provide selected keypoints")
                bbox = _normalized_bbox(raw_bbox)
        else:
            if raw_bbox is not None:
                raise ValueError("Only YOLO miss-recovery frames may provide a new bounding box")
            bbox = parent.annotation.bbox

        points = dict(parent.annotation.points)
        for name, raw_point in raw_points.items():
            if name not in selected_keypoints or not isinstance(raw_point, dict):
                raise ValueError(f"Unknown or invalid keypoint: {name}")
            visibility = Visibility(int(raw_point.get("v", 0)))
            points[name] = Keypoint(
                x=raw_point.get("x"),
                y=raw_point.get("y"),
                visibility=visibility,
                reason=raw_point.get("reason"),
            )
        if status is AnnotationStatus.REJECT_FRAME:
            bbox, points = None, {}
        annotation = FrameAnnotation(
            frame_id=parent.annotation.frame_id,
            image_path=parent.annotation.image_path,
            bbox=bbox,
            points=points,
            status=status,
            person_index=int(item.get("person_index", parent.annotation.person_index)),
            reason=item.get("reason"),
        )
        return AnnotationRevision(
            revision_id=uuid4().hex,
            kind=RevisionKind.CODEX_PROPOSAL,
            annotation=annotation,
            author="review-pose-labels",
            parent_revision_id=parent.revision_id,
        )

    def _archive_auto_reject(self, proposal: AnnotationRevision, batch: dict) -> None:
        directory = self.workspace.final_review_dir / "rejected"
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "revision": revision_to_dict(proposal),
            "metadata": {
                "review_mode": batch.get("review_mode", "yolo_miss_recovery"),
                "yolo_status": batch.get("yolo_status", "no_person_detected"),
                "auto_discarded": True,
            },
        }
        (directory / f"{proposal.annotation.frame_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @staticmethod
    def _remove_review_batch_frame(batch_directory: Path, frame_id: str) -> None:
        manifest_path = batch_directory / "manifest.json"
        batch = _load_json(manifest_path)
        frame = next((item for item in batch.get("frames", []) if item.get("frame_id") == frame_id), None)
        if frame is None:
            return
        for path in (
            batch_directory / frame.get("image", ""),
            batch_directory / "prelabels" / f"{frame_id}.txt",
            batch_directory / "codex_output" / f"{frame_id}.json",
        ):
            if path.is_file() and _is_under(path, batch_directory):
                path.unlink()
        contact_sheet = batch_directory / "contact_sheet.jpg"
        if contact_sheet.is_file():
            contact_sheet.unlink()
        batch["frames"] = [item for item in batch["frames"] if item.get("frame_id") != frame_id]
        manifest_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")


class HumanReviewPackageBuilder:
    """Place original labels and Skill proposals side by side for final human approval."""

    def __init__(self, workspace: DatasetWorkspace) -> None:
        self.workspace = workspace

    def create(self, batch: dict, proposals: list[AnnotationRevision], *, frame_ids: set[str] | None = None) -> Path:
        batch_id = str(batch["batch_id"])
        directory = self.workspace.human_review_dir / f"{batch_id}-{uuid4().hex[:6]}"
        images_dir = directory / "images"
        images_dir.mkdir(parents=True)
        proposal_by_frame = {proposal.annotation.frame_id: proposal for proposal in proposals}
        frames = []
        for frame in batch.get("frames", []):
            if frame_ids is not None and frame["frame_id"] not in frame_ids:
                continue
            image_name = Path(frame["image"]).name
            source_image = Path(frame["source_image"])
            _link_or_copy(source_image, images_dir / image_name)
            proposal = proposal_by_frame.get(frame["frame_id"])
            frames.append(
                {
                    **frame,
                    "image": str(Path("images") / image_name),
                    "codex_proposal": annotation_to_dict(proposal.annotation) if proposal is not None else None,
                    "codex_proposal_revision_id": proposal.revision_id if proposal is not None else None,
                    "review_mode": batch.get("review_mode", "yolo_prelabel"),
                    "yolo_status": batch.get("yolo_status", "person_detected"),
                }
            )
        payload = {
            "schema_version": 1,
            "stage": "human_review",
            "source_batch_id": batch_id,
            "coordinate_space": "normalized_0_1",
            "keypoint_schema": "coco17",
            "review_mode": batch.get("review_mode", "yolo_prelabel"),
            "yolo_status": batch.get("yolo_status", "person_detected"),
            "selected_keypoints": batch.get("selected_keypoints", list(KeypointSettingsService(self.workspace).load().selected_keypoints)),
            "frames": frames,
        }
        (directory / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory


def _load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _normalized_bbox(raw_bbox) -> tuple[float, float, float, float]:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        raise ValueError("YOLO miss-recovery corrections require bbox [x_center, y_center, width, height]")
    try:
        bbox = tuple(float(value) for value in raw_bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bounding box values must be numbers") from exc
    if any(value < 0.0 or value > 1.0 for value in bbox) or bbox[2] <= 0.0 or bbox[3] <= 0.0:
        raise ValueError("Bounding box must be normalized with positive width and height")
    return bbox


def _is_under(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False
