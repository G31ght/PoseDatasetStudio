import tempfile
import unittest
from pathlib import Path

from pose_dataset_studio.domain.annotations import AnnotationRevision, AnnotationStatus, FrameAnnotation, RevisionKind
from pose_dataset_studio.storage.repository import DatasetRepository, FrameRecord, SourceRecord


class DatasetRepositoryTest(unittest.TestCase):
    def test_revisions_are_appended_and_restored(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repository = DatasetRepository(Path(temp_dir) / "state.sqlite3")
            repository.add_source(SourceRecord("source", "/tmp/source", "video", "Source"))
            repository.add_frame(FrameRecord("frame", "source", "/tmp/frame.jpg", 0, 100, 100))
            revision = AnnotationRevision(
                revision_id="revision-1",
                kind=RevisionKind.PRELABEL,
                annotation=FrameAnnotation(
                    frame_id="frame",
                    image_path="/tmp/frame.jpg",
                    bbox=(0.5, 0.5, 0.4, 0.5),
                    status=AnnotationStatus.NEEDS_HUMAN_REVIEW,
                ),
                author="yolo26x-pose",
            )

            repository.append_revision(revision)
            restored = repository.revisions_for_frame("frame")

            self.assertEqual(restored, [revision])
