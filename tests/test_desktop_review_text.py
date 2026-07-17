import unittest

from pose_dataset_studio.app.desktop import codex_review_text


class CodexReviewTextTest(unittest.TestCase):
    def test_shows_imported_status_and_reason(self):
        text = codex_review_text({
            "status": "needs_human_review",
            "reason": "侧身遮挡使左右髋膝无法可靠区分。",
        })

        self.assertIn("状态：需要人工复核", text)
        self.assertIn("评论：侧身遮挡使左右髋膝无法可靠区分。", text)

    def test_explains_missing_proposal_or_reason(self):
        self.assertEqual(codex_review_text(None), "当前帧没有 Codex 判断。")
        self.assertIn("未提供文字说明", codex_review_text({"status": "accept"}))
