import json
import tempfile
import unittest
from pathlib import Path

from pose_dataset_studio.services.codex_task_service import CodexTaskService
from pose_dataset_studio.services.keypoint_settings_service import TORSO_PRIMARY_KEYPOINTS


class CodexTaskServiceTest(unittest.TestCase):
    def test_prompt_marks_task_copied_and_matching_output_files_drive_progress(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir) / "batch"
            (batch / "images").mkdir(parents=True)
            (batch / "images" / "frame_a.jpg").touch()
            (batch / "images" / "frame_b.jpg").touch()
            (batch / "manifest.json").write_text(json.dumps({
                "batch_id": "batch-a",
                "frames": [
                    {"frame_id": "frame_a", "image": "images/frame_a.jpg"},
                    {"frame_id": "frame_b", "image": "images/frame_b.jpg"},
                ],
            }), encoding="utf-8")
            service = CodexTaskService()

            prompt = service.prepare_prompt(batch)
            before = service.inspect(batch)
            (batch / "codex_output" / "frame_a.json").write_text("{}", encoding="utf-8")
            underway = service.inspect(batch)
            (batch / "codex_output" / "corrections.json").write_text("{}", encoding="utf-8")
            done = service.inspect(batch)

            self.assertIn("$review-pose-labels", prompt)
            self.assertIn("PoseDatasetStudio/codex_output", prompt)
            self.assertNotIn(str(batch.resolve()), prompt)
            self.assertTrue(before.copied)
            self.assertEqual(before.state, "未开始")
            self.assertEqual(underway.state, "已开始")
            self.assertEqual((underway.completed_frames, underway.total_frames), (1, 2))
            self.assertEqual(done.state, "已结束")
            self.assertIsNotNone(service.pending_corrections(batch, stable_seconds=0))
            service.mark_imported(batch, batch / "codex_output" / "corrections.json")
            self.assertTrue(service.inspect(batch).imported)
            self.assertIsNone(service.pending_corrections(batch, stable_seconds=0))

            service.mark_hidden(batch)
            self.assertTrue(service.inspect(batch).hidden)

    def test_import_failure_is_exposed_as_a_fault_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir) / "batch"
            (batch / "images").mkdir(parents=True)
            (batch / "images" / "frame_a.jpg").touch()
            (batch / "manifest.json").write_text(json.dumps({
                "batch_id": "batch-a",
                "frames": [{"frame_id": "frame_a", "image": "images/frame_a.jpg"}],
            }), encoding="utf-8")
            corrections = batch / "codex_output" / "corrections.json"
            corrections.parent.mkdir()
            corrections.write_text("{}", encoding="utf-8")

            service = CodexTaskService()
            service.mark_import_failure(batch, corrections)
            status = service.inspect(batch)

            self.assertTrue(status.import_failed)
            self.assertEqual(status.state, "故障")

    def test_prompt_limits_skill_review_to_the_batch_keypoint_scope(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir) / "batch"
            batch.mkdir()
            (batch / "manifest.json").write_text(json.dumps({
                "batch_id": "batch-a",
                "selected_keypoints": list(TORSO_PRIMARY_KEYPOINTS),
                "frames": [],
            }), encoding="utf-8")

            prompt = CodexTaskService().prepare_prompt(batch)

            self.assertIn("只审核这些关键点", prompt)
            self.assertIn("left_shoulder", prompt)
            self.assertIn("right_knee", prompt)

    def test_default_prompt_requires_an_independent_correction_when_evidence_is_clear(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir) / "batch"
            batch.mkdir()
            (batch / "manifest.json").write_text(json.dumps({"batch_id": "batch-a", "frames": []}), encoding="utf-8")

            prompt = CodexTaskService().prepare_prompt(batch)

            self.assertIn("独立定位", prompt)
            self.assertIn("prelabels 只是初稿", prompt)
            self.assertIn("必须 corrected", prompt)

    def test_workspace_prompt_template_can_be_customized_with_safe_placeholders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir) / "workspace"
            batch = workspace / "review_batches" / "batch"
            batch.mkdir(parents=True)
            (batch / "manifest.json").write_text(json.dumps({
                "batch_id": "batch-a",
                "selected_keypoints": ["left_hip"],
                "frames": [],
            }), encoding="utf-8")
            CodexTaskService.save_prompt_template(
                workspace, "批次={batch_directory}\n输出={output_directory}\n关键点={selected_keypoints}"
            )

            prompt = CodexTaskService().prepare_prompt(batch)

            self.assertIn("关键点=left_hip", prompt)
            self.assertIn("输出=PoseDatasetStudio/codex_output", prompt)
            self.assertNotIn("{output_directory}", prompt)
            CodexTaskService.reset_prompt_template(workspace)
            self.assertEqual(
                CodexTaskService.load_prompt_template(workspace), CodexTaskService.DEFAULT_PROMPT_TEMPLATE
            )

    def test_yolo_miss_recovery_uses_its_own_prompt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir) / "workspace" / "review_batches" / "batch"
            batch.mkdir(parents=True)
            (batch / "manifest.json").write_text(json.dumps({
                "batch_id": "batch-a",
                "review_mode": "yolo_miss_recovery",
                "selected_keypoints": ["left_hip"],
                "frames": [],
            }), encoding="utf-8")

            prompt = CodexTaskService().prepare_prompt(batch)

            self.assertIn("YOLO 漏检批次", prompt)
            self.assertIn("从零写 normalized bbox 与所选点", prompt)
