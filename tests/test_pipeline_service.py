import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.pipeline_service import DatasetPipeline, PipelineResult


class DatasetPipelineInboxTest(unittest.TestCase):
    def test_successfully_processed_inbox_video_is_deleted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = DatasetWorkspace(Path(temp_dir) / "workspace")
            video = workspace.inbox_dir / "sample.mp4"
            video.write_bytes(b"placeholder")
            pipeline = DatasetPipeline(workspace)
            result = PipelineResult("source", 1, 1, workspace.yolo_review_dir, ())

            with patch.object(pipeline, "process_video", return_value=result) as process_video:
                results = pipeline.process_inbox(model_path="local-model.pt")

            self.assertEqual(results, [result])
            process_video.assert_called_once()
            self.assertFalse(video.exists())

    def test_inbox_video_is_kept_when_processing_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = DatasetWorkspace(Path(temp_dir) / "workspace")
            video = workspace.inbox_dir / "sample.mp4"
            video.write_bytes(b"placeholder")
            pipeline = DatasetPipeline(workspace)

            with patch.object(pipeline, "process_video", side_effect=RuntimeError("YOLO failed")):
                with self.assertRaisesRegex(RuntimeError, "YOLO failed"):
                    pipeline.process_inbox(model_path="local-model.pt")

            self.assertTrue(video.exists())
