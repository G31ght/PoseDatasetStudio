import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from pose_dataset_studio.domain.annotations import AnnotationRevision, AnnotationStatus, FrameAnnotation, Keypoint, RevisionKind, Visibility
from pose_dataset_studio.domain.serialization import revision_to_dict
from pose_dataset_studio.services.correction_service import CorrectionManifestImporter
from pose_dataset_studio.services.human_review_service import HumanReviewService
from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.review_batch_service import ReviewBatchBuilder


class HumanReviewServiceTest(unittest.TestCase):
    def test_manual_final_revision_is_exported_and_cleans_completed_package(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "frame.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            frame = workspace.repository.frames_for_source(source.source_id)[0]
            workspace.repository.append_revision(
                AnnotationRevision(
                    revision_id=uuid4().hex,
                    kind=RevisionKind.PRELABEL,
                    annotation=FrameAnnotation(
                        frame_id=frame.frame_id, image_path=frame.image_path, bbox=(0.5, 0.5, 0.4, 0.6),
                        status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                    ),
                    author="test",
                )
            )
            batch = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=1)[0]
            correction_path = root / "corrections.json"
            correction_path.write_text(json.dumps({
                "source": {"batch_id": batch.batch_id, "coordinate_space": "normalized_0_1", "keypoint_schema": "coco17"},
                "frames": [{"frame_id": frame.frame_id, "status": "corrected", "points": {}}],
            }), encoding="utf-8")
            package = CorrectionManifestImporter(workspace).import_file(batch.directory, correction_path).human_review_package

            result = HumanReviewService(workspace).save(
                package,
                frame.frame_id,
                decision="manual",
                point_overrides={"left_hip": Keypoint(0.4, 0.7, Visibility.VISIBLE, "human adjustment")},
            )

            self.assertEqual(result.annotation.status, AnnotationStatus.CORRECTED)
            self.assertEqual(result.annotation.point("left_hip").x, 0.4)
            self.assertEqual(workspace.repository.revisions_for_frame(frame.frame_id)[-1].kind, RevisionKind.HUMAN_FINAL)
            self.assertTrue(result.package_completed)
            self.assertTrue((workspace.final_review_dir / "images" / f"{frame.frame_id}.jpg").is_file())
            self.assertTrue((workspace.final_review_dir / "labels" / f"{frame.frame_id}.txt").is_file())
            self.assertTrue((workspace.final_review_dir / "annotations" / f"{frame.frame_id}.json").is_file())
            self.assertFalse(package.exists())
            self.assertFalse(batch.directory.exists())

    def test_each_frame_is_removed_independently_before_the_batch_is_cleaned(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            for name in ("first.jpg", "second.jpg"):
                cv2.imwrite(str(images / name), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            frames = workspace.repository.frames_for_source(source.source_id)
            for frame in frames:
                workspace.repository.append_revision(AnnotationRevision(
                    revision_id=uuid4().hex,
                    kind=RevisionKind.PRELABEL,
                    annotation=FrameAnnotation(
                        frame_id=frame.frame_id, image_path=frame.image_path, bbox=(0.5, 0.5, 0.4, 0.6),
                        status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                    ),
                    author="test",
                ))
            batch = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=2, minimum_difference=0)[0]
            correction_path = root / "corrections.json"
            correction_path.write_text(json.dumps({
                "source": {"batch_id": batch.batch_id, "coordinate_space": "normalized_0_1", "keypoint_schema": "coco17"},
                "frames": [
                    {"frame_id": frame.frame_id, "status": "corrected", "points": {}}
                    for frame in frames
                ],
            }), encoding="utf-8")
            package = CorrectionManifestImporter(workspace).import_file(batch.directory, correction_path).human_review_package
            first_human_image = package / next(
                item["image"] for item in json.loads((package / "manifest.json").read_text(encoding="utf-8"))["frames"]
                if item["frame_id"] == frames[0].frame_id
            )

            first_result = HumanReviewService(workspace).save(package, frames[0].frame_id, decision="keep_prelabel")

            remaining = json.loads((package / "manifest.json").read_text(encoding="utf-8"))["frames"]
            self.assertFalse(first_result.package_completed)
            self.assertEqual([item["frame_id"] for item in remaining], [frames[1].frame_id])
            self.assertFalse(first_human_image.exists())
            self.assertTrue(batch.directory.exists())
            remaining_batch = json.loads((batch.directory / "manifest.json").read_text(encoding="utf-8"))["frames"]
            self.assertEqual([item["frame_id"] for item in remaining_batch], [frames[1].frame_id])

            second_result = HumanReviewService(workspace).save(package, frames[1].frame_id, decision="keep_prelabel")

            self.assertTrue(second_result.package_completed)
            self.assertFalse(package.exists())
            self.assertFalse(batch.directory.exists())

    def test_completed_frame_can_be_restored_from_history_for_another_human_review(self):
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
                annotation=FrameAnnotation(
                    frame_id=frame.frame_id, image_path=frame.image_path, bbox=(0.5, 0.5, 0.4, 0.6),
                    status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                ),
                author="test",
            ))
            batch = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=1)[0]
            correction_path = root / "corrections.json"
            correction_path.write_text(json.dumps({
                "source": {"batch_id": batch.batch_id, "coordinate_space": "normalized_0_1", "keypoint_schema": "coco17"},
                "frames": [{"frame_id": frame.frame_id, "status": "corrected", "points": {}}],
            }), encoding="utf-8")
            package = CorrectionManifestImporter(workspace).import_file(batch.directory, correction_path).human_review_package
            service = HumanReviewService(workspace)
            service.save(package, frame.frame_id, decision="accept_proposal")

            history = service.completed_history()
            self.assertEqual([item.frame_id for item in history], [frame.frame_id])
            restored = service.undo(history[0].history_path)
            manifest = json.loads((restored.package_directory / "manifest.json").read_text(encoding="utf-8"))

            self.assertEqual([item["frame_id"] for item in manifest["frames"]], [frame.frame_id])
            self.assertIsNotNone(manifest["frames"][0]["prelabel"])
            self.assertIsNotNone(manifest["frames"][0]["codex_proposal"])
            self.assertEqual(service.completed_history(), [])
            self.assertFalse((workspace.final_review_dir / "annotations" / f"{frame.frame_id}.json").exists())
            self.assertFalse((workspace.final_review_dir / "images" / f"{frame.frame_id}.jpg").exists())
            self.assertFalse((workspace.final_review_dir / "labels" / f"{frame.frame_id}.txt").exists())
            self.assertEqual(
                workspace.repository.latest_revision(frame.frame_id, RevisionKind.HUMAN_FINAL).kind,
                RevisionKind.HUMAN_FINAL,
            )

    def test_history_keeps_only_the_latest_five_undo_snapshots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = DatasetWorkspace(Path(temp_dir) / "workspace")
            service = HumanReviewService(workspace)
            annotations_dir = workspace.final_review_dir / "annotations"
            annotations_dir.mkdir(parents=True)
            for index in range(6):
                frame_id = f"frame-{index}"
                revision = AnnotationRevision(
                    revision_id=uuid4().hex,
                    kind=RevisionKind.HUMAN_FINAL,
                    annotation=FrameAnnotation(
                        frame_id=frame_id,
                        image_path=f"/tmp/{frame_id}.jpg",
                        bbox=(0.5, 0.5, 0.4, 0.6),
                        status=AnnotationStatus.ACCEPT,
                    ),
                    author="human-reviewer",
                )
                (annotations_dir / f"{frame_id}.json").write_text(json.dumps({
                    "revision": revision_to_dict(revision),
                    "metadata": {},
                }), encoding="utf-8")
                service._record_history_snapshot(frame_id)

            self.assertEqual(len(list(service.history_dir.glob("*.json"))), 5)
            self.assertEqual([item.frame_id for item in service.completed_history()], [
                "frame-5", "frame-4", "frame-3", "frame-2", "frame-1",
            ])
