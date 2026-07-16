import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from pose_dataset_studio.domain.annotations import AnnotationRevision, AnnotationStatus, FrameAnnotation, RevisionKind
from pose_dataset_studio.services.correction_service import CorrectionManifestImporter
from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.review_batch_service import ReviewBatchBuilder


class CorrectionManifestImporterTest(unittest.TestCase):
    def test_imports_append_only_proposal_and_creates_human_review_package(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "frame.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            frame = workspace.repository.frames_for_source(source.source_id)[0]
            revision = AnnotationRevision(
                revision_id=uuid4().hex,
                kind=RevisionKind.PRELABEL,
                annotation=FrameAnnotation(
                    frame_id=frame.frame_id,
                    image_path=frame.image_path,
                    bbox=(0.5, 0.5, 0.4, 0.6),
                    status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                ),
                author="test",
            )
            workspace.repository.append_revision(revision)
            batches = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=1)
            corrections = {
                "schema_version": 1,
                "source": {
                    "batch_id": batches[0].batch_id,
                    "coordinate_space": "normalized_0_1",
                    "keypoint_schema": "coco17",
                },
                "frames": [
                    {
                        "frame_id": frame.frame_id,
                        "status": "corrected",
                        "points": {"left_hip": {"x": 0.4, "y": 0.7, "v": 2, "reason": "visible hip"}},
                        "reason": "one reliable correction",
                    }
                ],
            }
            corrections_path = root / "corrections.json"
            corrections_path.write_text(json.dumps(corrections), encoding="utf-8")

            result = CorrectionManifestImporter(workspace).import_file(batches[0].directory, corrections_path)

            proposals = workspace.repository.revisions_for_frame(frame.frame_id)
            self.assertEqual(proposals[-1].kind, RevisionKind.CODEX_PROPOSAL)
            self.assertEqual(proposals[-1].annotation.status, AnnotationStatus.CORRECTED)
            self.assertEqual(proposals[-1].annotation.point("left_hip").x, 0.4)
            self.assertTrue((result.human_review_package / "images" / Path(frame.image_path).name).is_file())
            self.assertTrue((result.human_review_package / "manifest.json").is_file())

    def test_rejects_correction_for_a_joint_outside_batch_scope(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "frame.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            frame = workspace.repository.frames_for_source(source.source_id)[0]
            workspace.repository.append_revision(AnnotationRevision(
                revision_id=uuid4().hex,
                kind=RevisionKind.PRELABEL,
                annotation=FrameAnnotation(frame.frame_id, frame.image_path, (0.5, 0.5, 0.4, 0.6)),
                author="test",
            ))
            batch = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=1)[0]
            corrections_path = root / "corrections.json"
            corrections_path.write_text(json.dumps({
                "frames": [{
                    "frame_id": frame.frame_id,
                    "status": "corrected",
                    "points": {"nose": {"x": 0.4, "y": 0.7, "v": 2}},
                }],
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Unknown or invalid keypoint: nose"):
                CorrectionManifestImporter(workspace).import_file(batch.directory, corrections_path)

    def test_yolo_miss_recovery_can_create_bbox_and_send_person_to_human_review(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "frame.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            frame = workspace.repository.frames_for_source(source.source_id)[0]
            workspace.repository.append_revision(AnnotationRevision(
                revision_id=uuid4().hex,
                kind=RevisionKind.PRELABEL,
                annotation=FrameAnnotation(frame.frame_id, frame.image_path, None),
                author="test",
            ))
            batch = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=1)[0]
            self.assertEqual(batch.review_mode, "yolo_miss_recovery")
            corrections_path = root / "corrections.json"
            corrections_path.write_text(json.dumps({
                "source": {"batch_id": batch.batch_id, "coordinate_space": "normalized_0_1", "keypoint_schema": "coco17"},
                "frames": [{
                    "frame_id": frame.frame_id,
                    "status": "corrected",
                    "bbox": [0.5, 0.5, 0.4, 0.6],
                    "points": {"left_hip": {"x": 0.4, "y": 0.7, "v": 2, "reason": "visible"}},
                }],
            }), encoding="utf-8")

            result = CorrectionManifestImporter(workspace).import_file(batch.directory, corrections_path)

            self.assertIsNotNone(result.human_review_package)
            self.assertEqual(result.auto_rejected, 0)
            proposal = workspace.repository.revisions_for_frame(frame.frame_id)[-1]
            self.assertEqual(proposal.annotation.bbox, (0.5, 0.5, 0.4, 0.6))
            package_manifest = json.loads((result.human_review_package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(package_manifest["review_mode"], "yolo_miss_recovery")

    def test_yolo_miss_recovery_reject_is_archived_without_human_review(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "frame.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            frame = workspace.repository.frames_for_source(source.source_id)[0]
            workspace.repository.append_revision(AnnotationRevision(
                revision_id=uuid4().hex,
                kind=RevisionKind.PRELABEL,
                annotation=FrameAnnotation(frame.frame_id, frame.image_path, None),
                author="test",
            ))
            batch = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=1)[0]
            corrections_path = root / "corrections.json"
            corrections_path.write_text(json.dumps({
                "frames": [{"frame_id": frame.frame_id, "status": "reject_frame", "points": {}, "reason": "no person"}],
            }), encoding="utf-8")

            result = CorrectionManifestImporter(workspace).import_file(batch.directory, corrections_path)

            self.assertIsNone(result.human_review_package)
            self.assertEqual(result.auto_rejected, 1)
            self.assertTrue(result.batch_completed)
            self.assertTrue((workspace.final_review_dir / "rejected" / f"{frame.frame_id}.json").is_file())
            self.assertEqual(json.loads((batch.directory / "manifest.json").read_text(encoding="utf-8"))["frames"], [])
