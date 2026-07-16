import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pose_dataset_studio.domain.annotations import RevisionKind
from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.prelabel_service import (
    LocalYoloPrelabeler,
    PoseCandidate,
    PrimaryPersonSelector,
    _validate_model_compatibility,
)
from pose_dataset_studio.services.keypoint_settings_service import TORSO_PRIMARY_KEYPOINTS


class _FakeBoxes:
    xywhn = np.array([[0.5, 0.5, 0.6, 0.8]], dtype=float)
    conf = np.array([0.91], dtype=float)


class _FakeKeypoints:
    xyn = np.array([[[0.1 + index * 0.01, 0.2 + index * 0.01] for index in range(17)]], dtype=float)
    conf = np.full((1, 17), 0.9, dtype=float)


class _FakeResult:
    boxes = _FakeBoxes()
    keypoints = _FakeKeypoints()


class _FakeModel:
    def predict(self, **_kwargs):
        return [_FakeResult()]


class _FailingModel:
    def predict(self, **_kwargs):
        raise AssertionError("Existing frames must not be inferred again")


class LocalYoloPrelabelerTest(unittest.TestCase):
    def test_selector_prefers_continuity_after_initial_largest_person(self):
        selector = PrimaryPersonSelector()
        large = PoseCandidate(0, (0.2, 0.5, 0.5, 0.5), {}, 0.7)
        nearby = PoseCandidate(1, (0.23, 0.5, 0.45, 0.5), {}, 0.5)
        distant = PoseCandidate(2, (0.9, 0.5, 0.7, 0.7), {}, 0.99)

        self.assertIs(selector.select([large, nearby]), large)
        self.assertIs(selector.select([nearby, distant]), nearby)

    def test_fake_yolo_result_becomes_a_prelabel_revision_and_label_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "frame.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)

            revisions = LocalYoloPrelabeler(model=_FakeModel()).prelabel_source(workspace, source.source_id)

            self.assertEqual(len(revisions), 1)
            self.assertEqual(revisions[0].kind, RevisionKind.PRELABEL)
            self.assertIn("left_hip", revisions[0].annotation.points)
            self.assertEqual(tuple(revisions[0].annotation.points), TORSO_PRIMARY_KEYPOINTS)
            self.assertTrue((workspace.prelabels_dir / source.source_id / f"{revisions[0].annotation.frame_id}.txt").is_file())

    def test_yolo26_requires_compatible_ultralytics(self):
        with self.assertRaisesRegex(RuntimeError, "ultralytics >= 8.4.80"):
            _validate_model_compatibility(Path("yolo26x-pose.pt"), "8.3.78")
        _validate_model_compatibility(Path("yolo26x-pose.pt"), "8.4.80")

    def test_resume_skips_existing_prelabels_and_reports_completed_progress(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            cv2.imwrite(str(images / "first.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            cv2.imwrite(str(images / "second.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            LocalYoloPrelabeler(model=_FakeModel()).prelabel_source(workspace, source.source_id)

            progress = []
            resumed = LocalYoloPrelabeler(model=_FailingModel()).prelabel_source(
                workspace,
                source.source_id,
                skip_existing=True,
                progress_callback=lambda completed, total: progress.append((completed, total)),
            )

            self.assertEqual(resumed, [])
            self.assertEqual(progress[-1], (2, 2))
            for frame in workspace.repository.frames_for_source(source.source_id):
                self.assertEqual(len(workspace.repository.revisions_for_frame(frame.frame_id)), 1)
