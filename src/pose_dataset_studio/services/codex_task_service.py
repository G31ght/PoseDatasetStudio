"""Small local task protocol for handing review batches to Codex and tracking results."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class CodexTaskStatus:
    copied: bool
    imported: bool
    import_failed: bool
    hidden: bool
    state: str
    completed_frames: int
    total_frames: int
    output_directory: Path
    corrections_file: Path


class CodexTaskService:
    """Track one review batch through its small, explicit local output directory."""

    OUTPUT_DIRECTORY = "codex_output"
    STATE_FILE = "codex_task.json"
    CORRECTIONS_FILE = "corrections.json"
    PROMPT_FILE = "codex_prompt.txt"
    MISS_PROMPT_FILE = "codex_miss_prompt.txt"
    MISS_RECOVERY_REVIEW = "yolo_miss_recovery"
    DEFAULT_PROMPT_TEMPLATE = (
        "使用 $review-pose-labels 审核批次：{batch_directory}\n"
        "{keypoint_instruction}"
        "先仅凭图像独立定位所选点，再逐点对照 prelabels；prelabels 只是初稿，不是答案。\n"
        "若视觉依据充分且你不同意 YOLO，必须 corrected，并在 points 写你认为正确的坐标和简短 reason；"
        "不要仅转人工复核。\n"
        "原标注合理则 accept；只有位置或左右归属无法可靠判断时才 needs_human_review 或 v=0；不猜。\n"
        "逐帧写 {output_directory}/<frame_id>.json：{\"frame_id\":\"<frame_id>\",\"status\":\"...\"}。\n"
        "完成后写 {output_directory}/corrections.json（完整 manifest：batch_id、normalized_0_1、coco17）。"
        "仅改所选点；变更或拒绝写简短 reason；勿改输入。"
    )
    DEFAULT_MISS_PROMPT_TEMPLATE = (
        "使用 $review-pose-labels 审核 YOLO 漏检批次：{batch_directory}\n"
        "{keypoint_instruction}"
        "每帧：无人或所选点无法可靠定位则 reject_frame；否则 corrected，并从零写 normalized bbox 与所选点；不猜测。\n"
        "逐帧写 {output_directory}/<frame_id>.json：{\"frame_id\":\"<frame_id>\",\"status\":\"...\"}。\n"
        "完成后写 {output_directory}/corrections.json（完整 manifest：batch_id、normalized_0_1、coco17）。"
        "corrected 必含 bbox；勿改输入。"
    )

    @classmethod
    def prompt_template_path(cls, workspace_root: str | Path, *, review_mode: str = "yolo_prelabel") -> Path:
        file_name = cls.MISS_PROMPT_FILE if review_mode == cls.MISS_RECOVERY_REVIEW else cls.PROMPT_FILE
        return Path(workspace_root).expanduser().resolve() / file_name

    @classmethod
    def load_prompt_template(cls, workspace_root: str | Path, *, review_mode: str = "yolo_prelabel") -> str:
        default = cls.DEFAULT_MISS_PROMPT_TEMPLATE if review_mode == cls.MISS_RECOVERY_REVIEW else cls.DEFAULT_PROMPT_TEMPLATE
        path = cls.prompt_template_path(workspace_root, review_mode=review_mode)
        if not path.is_file():
            return default
        try:
            template = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"Cannot read Codex prompt template: {path}") from exc
        return template if template.strip() else default

    @classmethod
    def save_prompt_template(cls, workspace_root: str | Path, template: str, *, review_mode: str = "yolo_prelabel") -> None:
        if not template.strip():
            raise ValueError("Codex prompt cannot be empty")
        path = cls.prompt_template_path(workspace_root, review_mode=review_mode)
        path.write_text(template.strip() + "\n", encoding="utf-8")

    @classmethod
    def reset_prompt_template(cls, workspace_root: str | Path, *, review_mode: str = "yolo_prelabel") -> None:
        path = cls.prompt_template_path(workspace_root, review_mode=review_mode)
        if path.exists():
            path.unlink()

    def prepare_prompt(self, batch_directory: str | Path) -> str:
        batch_directory = Path(batch_directory).expanduser().resolve()
        manifest = _load_manifest(batch_directory)
        output_directory = batch_directory / self.OUTPUT_DIRECTORY
        output_directory.mkdir(exist_ok=True)
        state_path = batch_directory / self.STATE_FILE
        state = _load_json(state_path, default={})
        state.update({
            "schema_version": 1,
            "copied": True,
            "copied_at": datetime.now(timezone.utc).isoformat(),
            "batch_id": manifest["batch_id"],
        })
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        display_batch = _display_path(batch_directory)
        display_output = _display_path(output_directory)
        selected_keypoints = manifest.get("selected_keypoints", [])
        review_mode = str(manifest.get("review_mode", "yolo_prelabel"))
        selection_instruction = (
            f"只审核这些关键点：{'、'.join(str(name) for name in selected_keypoints)}；忽略其余关键点。\n"
            if selected_keypoints
            else ""
        )
        workspace_root = _workspace_root_for_batch(batch_directory)
        template = self.load_prompt_template(workspace_root, review_mode=review_mode)
        return (
            template
            .replace("{batch_directory}", str(display_batch))
            .replace("{output_directory}", str(display_output))
            .replace("{selected_keypoints}", "、".join(str(name) for name in selected_keypoints))
            .replace("{keypoint_instruction}", selection_instruction)
        )

    def inspect(self, batch_directory: str | Path) -> CodexTaskStatus:
        batch_directory = Path(batch_directory).expanduser().resolve()
        manifest = _load_manifest(batch_directory)
        output_directory = batch_directory / self.OUTPUT_DIRECTORY
        expected = {Path(frame["image"]).stem for frame in manifest.get("frames", [])}
        completed = set()
        if output_directory.is_dir():
            completed = {path.stem for path in output_directory.glob("*.json")} & expected
        corrections_file = output_directory / self.CORRECTIONS_FILE
        state_file = batch_directory / self.STATE_FILE
        task_state = _load_json(state_file, default={})
        copied = bool(task_state.get("copied", False))
        imported = bool(task_state.get("imported", False))
        import_failed = bool(task_state.get("failed_corrections_mtime_ns"))
        hidden = bool(task_state.get("hidden", False))
        if import_failed:
            state = "故障"
        elif corrections_file.is_file() or (expected and len(completed) == len(expected)):
            state = "已结束"
        elif completed:
            state = "已开始"
        else:
            state = "未开始"
        return CodexTaskStatus(
            copied=copied,
            imported=imported,
            import_failed=import_failed,
            hidden=hidden,
            state=state,
            completed_frames=len(completed),
            total_frames=len(expected),
            output_directory=output_directory,
            corrections_file=corrections_file,
        )

    def pending_corrections(self, batch_directory: str | Path, *, stable_seconds: float = 2.0) -> Path | None:
        """Return a final manifest only after its write has settled and only once."""
        batch_directory = Path(batch_directory).expanduser().resolve()
        corrections_file = batch_directory / self.OUTPUT_DIRECTORY / self.CORRECTIONS_FILE
        if not corrections_file.is_file() or time.time() - corrections_file.stat().st_mtime < stable_seconds:
            return None
        state = _load_json(batch_directory / self.STATE_FILE, default={})
        stamp = corrections_file.stat().st_mtime_ns
        if state.get("imported") or state.get("failed_corrections_mtime_ns") == stamp:
            return None
        return corrections_file

    def mark_imported(self, batch_directory: str | Path, corrections_file: str | Path) -> None:
        batch_directory = Path(batch_directory).expanduser().resolve()
        corrections_file = Path(corrections_file).expanduser().resolve()
        state_path = batch_directory / self.STATE_FILE
        state = _load_json(state_path, default={})
        state.update({
            "imported": True,
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "imported_corrections_mtime_ns": corrections_file.stat().st_mtime_ns,
        })
        state.pop("failed_corrections_mtime_ns", None)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def mark_import_failure(self, batch_directory: str | Path, corrections_file: str | Path) -> None:
        batch_directory = Path(batch_directory).expanduser().resolve()
        corrections_file = Path(corrections_file).expanduser().resolve()
        state_path = batch_directory / self.STATE_FILE
        state = _load_json(state_path, default={})
        state["failed_corrections_mtime_ns"] = corrections_file.stat().st_mtime_ns
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def mark_hidden(self, batch_directory: str | Path) -> None:
        """Hide an imported task from the queue without deleting its audit files."""
        batch_directory = Path(batch_directory).expanduser().resolve()
        state_path = batch_directory / self.STATE_FILE
        state = _load_json(state_path, default={})
        state.update({"hidden": True, "hidden_at": datetime.now(timezone.utc).isoformat()})
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_manifest(batch_directory: Path) -> dict:
    manifest = _load_json(batch_directory / "manifest.json")
    if not manifest.get("batch_id"):
        raise ValueError(f"Missing review batch manifest: {batch_directory}")
    return manifest


def _load_json(path: Path, *, default: dict | None = None) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is not None:
            return default
        raise ValueError(f"Missing file: {path}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _display_path(path: Path) -> Path:
    """Give Codex a portable project-relative path instead of a machine-specific absolute path."""
    project_root = Path(__file__).resolve().parents[3]
    try:
        return Path(project_root.name) / path.resolve().relative_to(project_root)
    except ValueError:
        return Path(project_root.name) / path.name


def _workspace_root_for_batch(batch_directory: Path) -> Path:
    """Review batches live directly below <workspace>/review_batches/."""
    return batch_directory.parent.parent
