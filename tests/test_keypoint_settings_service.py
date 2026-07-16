import tempfile
import unittest
from pathlib import Path

from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.keypoint_settings_service import (
    CUSTOM_PRESET,
    TORSO_PRIMARY_KEYPOINTS,
    KeypointSettingsService,
)


class KeypointSettingsServiceTest(unittest.TestCase):
    def test_defaults_to_torso_primary_and_persists_custom_selection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = DatasetWorkspace(Path(temp_dir) / "workspace")
            service = KeypointSettingsService(workspace)

            self.assertEqual(service.load().selected_keypoints, TORSO_PRIMARY_KEYPOINTS)
            saved = service.save(("nose", "left_hip"), preset=CUSTOM_PRESET)

            self.assertEqual(saved.preset, CUSTOM_PRESET)
            self.assertEqual(service.load().selected_keypoints, ("nose", "left_hip"))
            self.assertTrue(service.path.is_file())

    def test_rejects_empty_and_unknown_selection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = KeypointSettingsService(DatasetWorkspace(Path(temp_dir) / "workspace"))
            with self.assertRaisesRegex(ValueError, "At least one"):
                service.save(())
            with self.assertRaisesRegex(ValueError, "Unknown"):
                service.save(("not_a_joint",))
