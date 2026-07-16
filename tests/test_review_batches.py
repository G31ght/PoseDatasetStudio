import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from pose_dataset_studio.domain.annotations import AnnotationRevision, AnnotationStatus, FrameAnnotation, RevisionKind
from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.keypoint_settings_service import TORSO_PRIMARY_KEYPOINTS
from pose_dataset_studio.services.review_batch_service import ReviewBatchBuilder


class ReviewBatchBuilderTest(unittest.TestCase):
    def test_builds_portable_manifest_and_contact_sheet(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            for index, value in enumerate((0, 80, 160)):
                cv2.imwrite(str(images / f"frame_{index}.jpg"), np.full((32, 32, 3), value, dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            for frame in workspace.repository.frames_for_source(source.source_id):
                workspace.repository.append_revision(
                    AnnotationRevision(
                        revision_id=uuid4().hex,
                        kind=RevisionKind.PRELABEL,
                        annotation=FrameAnnotation(
                            frame_id=frame.frame_id,
                            image_path=frame.image_path,
                            bbox=(0.5, 0.5, 0.5, 0.6),
                            status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                        ),
                        author="test",
                    )
                )

            batches = ReviewBatchBuilder(workspace).create(source.source_id, batch_size=2, minimum_difference=1.0)

            self.assertEqual([len(batch.frame_ids) for batch in batches], [2, 1])
            manifest = json.loads((batches[0].directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["keypoint_schema"], "coco17")
            self.assertEqual(tuple(manifest["selected_keypoints"]), TORSO_PRIMARY_KEYPOINTS)
            self.assertEqual(len(manifest["frames"]), 2)
            self.assertTrue((batches[0].directory / "contact_sheet.jpg").is_file())
            self.assertTrue((batches[0].directory / "prelabels").is_dir())

    def test_publishes_only_complete_pending_batches_until_final_flush(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            for index, value in enumerate((0, 80, 160)):
                cv2.imwrite(str(images / f"frame_{index}.jpg"), np.full((32, 32, 3), value, dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            for frame in workspace.repository.frames_for_source(source.source_id):
                workspace.repository.append_revision(
                    AnnotationRevision(
                        revision_id=uuid4().hex,
                        kind=RevisionKind.PRELABEL,
                        annotation=FrameAnnotation(
                            frame_id=frame.frame_id,
                            image_path=frame.image_path,
                            bbox=(0.5, 0.5, 0.5, 0.6),
                            status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                        ),
                        author="test",
                    )
                )
            builder = ReviewBatchBuilder(workspace)

            first = builder.create_pending(source.source_id, batch_size=2, minimum_difference=1.0)
            repeated = builder.create_pending(source.source_id, batch_size=2, minimum_difference=1.0)
            final = builder.create_pending(source.source_id, batch_size=2, minimum_difference=1.0, include_partial=True)

            self.assertEqual([len(batch.frame_ids) for batch in first], [2])
            self.assertEqual(repeated, [])
            self.assertEqual([len(batch.frame_ids) for batch in final], [1])

    def test_routes_frames_without_a_person_detection_to_a_separate_recovery_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            for name in ("detected.jpg", "empty.jpg"):
                cv2.imwrite(str(images / name), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            detected, empty = workspace.repository.frames_for_source(source.source_id)
            for frame, bbox in ((detected, (0.5, 0.5, 0.5, 0.6)), (empty, None)):
                workspace.repository.append_revision(AnnotationRevision(
                    revision_id=uuid4().hex,
                    kind=RevisionKind.PRELABEL,
                    annotation=FrameAnnotation(
                        frame_id=frame.frame_id,
                        image_path=frame.image_path,
                        bbox=bbox,
                        status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                    ),
                    author="test",
                ))

            batches = ReviewBatchBuilder(workspace).create_pending(
                source.source_id, batch_size=1, include_partial=True
            )

            self.assertEqual(len(batches), 2)
            by_mode = {batch.review_mode: batch for batch in batches}
            self.assertEqual(by_mode["yolo_prelabel"].frame_ids, (detected.frame_id,))
            self.assertEqual(by_mode["yolo_miss_recovery"].frame_ids, (empty.frame_id,))
            recovery_manifest = json.loads(
                (by_mode["yolo_miss_recovery"].directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(recovery_manifest["yolo_status"], "no_person_detected")
