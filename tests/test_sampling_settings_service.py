import tempfile
import unittest
from pathlib import Path

from pose_dataset_studio.services.import_service import DatasetWorkspace
from pose_dataset_studio.services.sampling_settings_service import (
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    SamplingSettingsService,
)


class SamplingSettingsServiceTest(unittest.TestCase):
    def test_defaults_to_two_seconds_and_persists_interval(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = SamplingSettingsService(DatasetWorkspace(Path(temp_dir) / "workspace"))

            self.assertEqual(service.load().sample_interval_seconds, DEFAULT_SAMPLE_INTERVAL_SECONDS)
            saved = service.save(1.25)

            self.assertEqual(saved.sample_fps, 0.8)
            self.assertEqual(service.load().sample_interval_seconds, 1.25)

    def test_rejects_unreasonably_small_or_large_intervals(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = SamplingSettingsService(DatasetWorkspace(Path(temp_dir) / "workspace"))
            with self.assertRaisesRegex(ValueError, "sample interval"):
                service.save(0.1)
            with self.assertRaisesRegex(ValueError, "sample interval"):
                service.save(61)
