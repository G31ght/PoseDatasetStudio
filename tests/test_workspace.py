import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pose_dataset_studio.services.import_service import DatasetWorkspace


class DatasetWorkspaceTest(unittest.TestCase):
    def test_import_image_folder_creates_independent_frame_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "source_images"
            images.mkdir()
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            cv2.imwrite(str(images / "two.png"), image)
            cv2.imwrite(str(images / "one.jpg"), image)

            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_image_folder(images)
            records = workspace.repository.frames_for_source(source.source_id)

            self.assertEqual(len(records), 2)
            self.assertTrue(all(Path(record.image_path).is_file() for record in records))
            self.assertEqual((records[0].width, records[0].height), (32, 24))

    def test_video_import_registers_without_copying_the_video(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "clip.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
            for _ in range(10):
                writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
            writer.release()

            workspace = DatasetWorkspace(root / "workspace")
            source = workspace.import_video(video)
            records = workspace.extract_video_frames(source.source_id, sample_fps=2.0)

            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].timestamp_ms, 0)
            self.assertEqual(records[1].timestamp_ms, 500)
