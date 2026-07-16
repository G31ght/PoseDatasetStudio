"""A persistent, low-polling desktop interface for pose dataset correction."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PyQt6.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QToolButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..domain.annotations import COCO17_KEYPOINTS, AnnotationStatus, FrameAnnotation, Keypoint, Visibility
from ..domain.serialization import annotation_from_dict
from ..services.codex_task_service import CodexTaskService
from ..services.correction_service import CorrectionManifestImporter
from ..services.human_review_service import HumanReviewService
from ..services.import_service import DatasetWorkspace
from ..services.keypoint_settings_service import (
    CUSTOM_PRESET,
    PRESET_KEYPOINTS,
    KeypointSettingsService,
    filter_annotation,
    preset_for,
)
from ..services.pipeline_service import DatasetPipeline


class InboxWorker(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, int, int)
    batch_ready = pyqtSignal(object)

    def __init__(self, workspace_path: str, model_path: str, *, settle_seconds: float = 10.0) -> None:
        super().__init__()
        self.workspace_path = workspace_path
        self.model_path = model_path
        self.settle_seconds = settle_seconds

    def run(self) -> None:
        try:
            workspace = DatasetWorkspace(self.workspace_path)
            results = DatasetPipeline(workspace).process_inbox(
                model_path=self.model_path,
                min_age_seconds=self.settle_seconds,
                progress_callback=self.progress.emit,
                batch_ready_callback=self.batch_ready.emit,
            )
            self.completed.emit(results)
        except Exception as exc:  # Surface errors without terminating the desktop app.
            self.failed.emit(str(exc))


class PoseCanvas(QLabel):
    point_dragged = pyqtSignal(str, float, float)

    def __init__(self) -> None:
        super().__init__()
        self._image = QImage()
        self._annotations: list[tuple[FrameAnnotation, QColor]] = []
        self._editable_annotation: FrameAnnotation | None = None
        self._drawn_rect = None
        self._dragged_point: str | None = None
        self._drag_override: tuple[float, float] | None = None
        self.setMinimumSize(640, 480)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #17191d; color: #b7bdc9;")

    def set_frame(self, image_path: str, annotations: list[tuple[FrameAnnotation, QColor]]) -> None:
        self._image = QImage(image_path)
        self._annotations = annotations
        self._editable_annotation = next(
            (annotation for annotation, _color in reversed(annotations) if any(
                point.visibility is not Visibility.UNKNOWN for point in annotation.points.values()
            )),
            None,
        )
        self._dragged_point = None
        self._drag_override = None
        self.unsetCursor()
        self._render_pixmap()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        self._render_pixmap()

    def _render_pixmap(self) -> None:
        if self._image.isNull():
            self.setPixmap(QPixmap())
            self.setText("无法加载当前帧")
            self._drawn_rect = None
            return
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        rendered_width = max(1, int(self._image.width() * scale))
        rendered_height = max(1, int(self._image.height() * scale))
        rendered = self._image.scaled(
            rendered_width,
            rendered_height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter = QPainter(rendered)
        for annotation, color in self._annotations:
            painter.setPen(QPen(color, 2))
            radius = 7 if color == QColor("#ff9d2e") else 4 if color == QColor("#32c779") else 2
            for name, point in annotation.points.items():
                if point.visibility is Visibility.UNKNOWN or point.x is None or point.y is None:
                    continue
                point_x, point_y = point.x, point.y
                if annotation is self._editable_annotation and name == self._dragged_point and self._drag_override:
                    point_x, point_y = self._drag_override
                px, py = point_x * rendered_width, point_y * rendered_height
                painter.drawEllipse(int(px - radius), int(py - radius), radius * 2, radius * 2)
        painter.end()
        pixmap = QPixmap.fromImage(rendered)
        self.setText("")
        self.setPixmap(pixmap)
        x, y = (self.width() - pixmap.width()) / 2, (self.height() - pixmap.height()) / 2
        self._drawn_rect = (x, y, pixmap.width(), pixmap.height())

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() is not Qt.MouseButton.LeftButton or self._drawn_rect is None:
            return
        point = self._nearest_editable_point(event.position().x(), event.position().y())
        if point is None:
            return
        self._dragged_point = point
        self._drag_override = self._normalized_position(event.position().x(), event.position().y())
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self._render_pixmap()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._dragged_point is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        self._drag_override = self._normalized_position(event.position().x(), event.position().y())
        self._render_pixmap()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() is not Qt.MouseButton.LeftButton or self._dragged_point is None:
            return
        x, y = self._normalized_position(event.position().x(), event.position().y())
        name = self._dragged_point
        self._dragged_point = None
        self._drag_override = None
        self.unsetCursor()
        self.point_dragged.emit(name, x, y)
        event.accept()

    def _nearest_editable_point(self, x: float, y: float) -> str | None:
        if self._editable_annotation is None or self._drawn_rect is None:
            return None
        origin_x, origin_y, width, height = self._drawn_rect
        nearest_name = None
        nearest_distance = 16.0
        for name, point in self._editable_annotation.points.items():
            if point.visibility is Visibility.UNKNOWN or point.x is None or point.y is None:
                continue
            distance = ((origin_x + point.x * width - x) ** 2 + (origin_y + point.y * height - y) ** 2) ** 0.5
            if distance <= nearest_distance:
                nearest_name, nearest_distance = name, distance
        return nearest_name

    def _normalized_position(self, x: float, y: float) -> tuple[float, float]:
        assert self._drawn_rect is not None
        origin_x, origin_y, width, height = self._drawn_rect
        return (
            max(0.0, min(1.0, (x - origin_x) / width)),
            max(0.0, min(1.0, (y - origin_y) / height)),
        )


class DesktopWindow(QMainWindow):
    def __init__(self, workspace_path: str | None = None, model_path: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Pose Dataset Studio")
        self.resize(1240, 820)
        self.workspace_edit = QLineEdit(workspace_path or str(Path.cwd() / "workspace"))
        self.requested_model_path = model_path or ""
        self.worker: InboxWorker | None = None
        self.monitor_enabled = False
        self.current_package: Path | None = None
        self.current_manifest: dict | None = None
        self.current_frame: dict | None = None
        self.manual_points: dict[str, Keypoint] = {}

        self.timer = QTimer(self)
        self.timer.setInterval(5_000)
        self.timer.timeout.connect(self._poll_inbox)
        self.codex_status_timer = QTimer(self)
        self.codex_status_timer.setInterval(2_000)
        self.codex_status_timer.timeout.connect(self._refresh_selected_task_status)
        self.auto_import_timer = QTimer(self)
        self.auto_import_timer.setInterval(5_000)
        self.auto_import_timer.timeout.connect(self._auto_import_ready_corrections)

        tabs = QTabWidget()
        tabs.addTab(self._build_monitor_tab(), "自动处理")
        tabs.addTab(self._build_skill_tab(), "Codex 队列")
        tabs.addTab(self._build_human_tab(), "人工审核")
        tabs.addTab(self._build_keypoint_settings_tab(), "设置")
        tabs.currentChanged.connect(self._tab_changed)
        self.setCentralWidget(tabs)
        self.workspace_edit.editingFinished.connect(self._workspace_changed)
        self._refresh_models()
        self._load_keypoint_settings()
        self._load_codex_prompt_settings()
        self._set_lamp("idle", "等待启动")
        self.auto_import_timer.start()

    def _build_monitor_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        form = QFormLayout()
        workspace_row = QWidget()
        workspace_layout = QHBoxLayout(workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.addWidget(self.workspace_edit, 1)
        workspace_help = QToolButton()
        workspace_help.setText("?")
        workspace_help.setToolTip(
            "工程目录用于保存本次数据集的所有本地工作文件。\n\n"
            "请把原始视频放进：工程目录/inbox/\n\n"
            "frames、prelabels、review_batches 和 human_review 都由程序自动创建和管理；"
            "请不要手动把视频放进这些目录。"
        )
        workspace_help.setAccessibleName("工程目录使用说明")
        workspace_help.setFixedWidth(28)
        workspace_layout.addWidget(workspace_help)
        form.addRow("工程目录", workspace_row)
        model_row = QWidget()
        model_layout = QHBoxLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        self.model_selector = QComboBox()
        model_layout.addWidget(self.model_selector, 1)
        refresh_models = QPushButton("刷新")
        refresh_models.clicked.connect(self._refresh_models)
        model_layout.addWidget(refresh_models)
        browse_model = QPushButton("选择文件")
        browse_model.clicked.connect(self._browse_model)
        model_layout.addWidget(browse_model)
        form.addRow("YOLO pose 模型", model_row)
        layout.addLayout(form)
        controls = QHBoxLayout()
        self.monitor_button = QPushButton("开始监听 inbox")
        self.monitor_button.clicked.connect(self._toggle_monitor)
        controls.addWidget(self.monitor_button)
        controls.addStretch()
        layout.addLayout(controls)
        lamp_row = QHBoxLayout()
        self.lamp = QLabel()
        self.lamp.setFixedSize(18, 18)
        self.lamp.setFrameShape(QFrame.Shape.Box)
        self.monitor_status = QLabel()
        lamp_row.addWidget(self.lamp)
        lamp_row.addWidget(self.monitor_status)
        lamp_row.addStretch()
        layout.addLayout(lamp_row)
        self.process_log = QListWidget()
        layout.addWidget(QLabel("本次会话处理记录"))
        layout.addWidget(self.process_log, 1)
        layout.addWidget(QLabel("监听时仅每 5 秒读取一次 inbox 的一级目录；不会递归扫描图片、审核包或整个磁盘。"))
        return panel

    def _build_skill_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.skill_batches = QTreeWidget()
        self.skill_batches.setColumnCount(8)
        self.skill_batches.setHeaderLabels(("名称", "帧", "处理状态", "运行状态", "进度", "导入状态", "", ""))
        self.skill_batches.setRootIsDecorated(False)
        self.skill_batches.setAlternatingRowColors(True)
        self.skill_batches.setColumnWidth(0, 310)
        self.skill_batches.setColumnWidth(1, 55)
        self.skill_batches.setColumnWidth(2, 100)
        self.skill_batches.setColumnWidth(3, 95)
        self.skill_batches.setColumnWidth(4, 80)
        self.skill_batches.setColumnWidth(5, 100)
        self.skill_batches.setColumnWidth(6, 70)
        self.skill_batches.setColumnWidth(7, 70)
        self.skill_batches.itemDoubleClicked.connect(self._copy_codex_prompt)
        layout.addWidget(self.skill_batches, 1)
        self.skill_hint = QLabel("双击任务：复制可直接粘贴到 Codex 的提示词；结果会自动导入。隐藏仅在导入完成后可用。")
        layout.addWidget(self.skill_hint)
        return panel

    def _build_human_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.human_frames = QListWidget()
        self.human_frames.currentItemChanged.connect(self._load_human_frame)
        left_layout.addWidget(QLabel("待人工审核帧"))
        left_layout.addWidget(self.human_frames, 1)
        splitter.addWidget(left)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.canvas = PoseCanvas()
        self.canvas.point_dragged.connect(self._move_dragged_point)
        right_layout.addWidget(self.canvas, 1)
        self.frame_status = QLabel("选择一帧后可审核")
        right_layout.addWidget(self.frame_status)
        right_layout.addWidget(QLabel("直接拖动可见关键点（优先 Codex 建议）；松开后点击“保存手动点位”提交。"))
        actions = QHBoxLayout()
        for label, action in (
            ("接受 Codex 建议", "accept_proposal"),
            ("保留 YOLO 标签", "keep_prelabel"),
            ("保存手动点位", "manual"),
            ("拒绝此帧", "reject"),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, value=action: self._save_human_decision(value))
            actions.addWidget(button)
            if action == "keep_prelabel":
                self.keep_prelabel_button = button
        right_layout.addLayout(actions)
        splitter.addWidget(right)
        splitter.setSizes([300, 900])
        layout.addWidget(splitter, 1)
        layout.addWidget(QLabel("每次确认只处理当前帧：最终结果写入 exports/final_review，当前帧的过程副本随即清理。"))
        return panel

    def _build_keypoint_settings_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self._updating_keypoint_settings = True
        layout.addWidget(QLabel("项目级设置。后续的处理与审核选项都会放在这里。"))
        self.keypoint_section_toggle = QToolButton()
        self.keypoint_section_toggle.setText("关键点设置")
        self.keypoint_section_toggle.setCheckable(True)
        self.keypoint_section_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.keypoint_section_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.keypoint_section_toggle.toggled.connect(self._toggle_keypoint_settings_section)
        layout.addWidget(self.keypoint_section_toggle)
        self.keypoint_settings_section = QWidget()
        section_layout = QVBoxLayout(self.keypoint_settings_section)
        section_layout.setContentsMargins(18, 0, 0, 0)
        section_layout.addWidget(QLabel("选择需要保留的关键点。该范围会写入新建的审核批次，缩小 Codex 审核范围并减少 token 使用。"))
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("预设"))
        self.keypoint_preset = QComboBox()
        self.keypoint_preset.addItems([*PRESET_KEYPOINTS, CUSTOM_PRESET])
        self.keypoint_preset.currentTextChanged.connect(self._apply_keypoint_preset)
        preset_row.addWidget(self.keypoint_preset, 1)
        section_layout.addLayout(preset_row)
        self.keypoint_choices = QListWidget()
        self.keypoint_choices.itemChanged.connect(self._keypoint_choices_changed)
        for name in COCO17_KEYPOINTS:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.keypoint_choices.addItem(item)
        section_layout.addWidget(self.keypoint_choices, 1)
        save = QPushButton("保存关键点设置")
        save.clicked.connect(self._save_keypoint_settings)
        section_layout.addWidget(save)
        section_layout.addWidget(QLabel(
            "默认“躯干主体”：left_shoulder、right_shoulder、left_hip、right_hip、left_knee、right_knee。\n"
            "保存后对新启动的 YOLO 预标注和新建 Codex 批次生效；已创建的审核包保持当时的范围，避免历史审核结果发生变化。"
        ))
        self.keypoint_settings_section.setVisible(False)
        layout.addWidget(self.keypoint_settings_section, 1)
        self.codex_prompt_section_toggle = QToolButton()
        self.codex_prompt_section_toggle.setText("Codex 提示词")
        self.codex_prompt_section_toggle.setCheckable(True)
        self.codex_prompt_section_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.codex_prompt_section_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.codex_prompt_section_toggle.toggled.connect(self._toggle_codex_prompt_section)
        layout.addWidget(self.codex_prompt_section_toggle)
        self.codex_prompt_section = QWidget()
        prompt_layout = QVBoxLayout(self.codex_prompt_section)
        prompt_layout.setContentsMargins(18, 0, 0, 0)
        prompt_layout.addWidget(QLabel(
            "可用占位符：{batch_directory}、{output_directory}、{selected_keypoints}、{keypoint_instruction}。"
        ))
        prompt_layout.addWidget(QLabel("常规 YOLO 预标注批次"))
        self.codex_prompt_edit = QPlainTextEdit()
        self.codex_prompt_edit.setMinimumHeight(120)
        prompt_layout.addWidget(self.codex_prompt_edit)
        prompt_layout.addWidget(QLabel("YOLO 漏检回收批次（从零标注）"))
        self.codex_miss_prompt_edit = QPlainTextEdit()
        self.codex_miss_prompt_edit.setMinimumHeight(120)
        prompt_layout.addWidget(self.codex_miss_prompt_edit)
        prompt_actions = QHBoxLayout()
        save_prompt = QPushButton("保存两类提示词")
        save_prompt.clicked.connect(self._save_codex_prompt_settings)
        prompt_actions.addWidget(save_prompt)
        reset_prompt = QPushButton("两类均恢复默认")
        reset_prompt.clicked.connect(self._reset_codex_prompt_settings)
        prompt_actions.addWidget(reset_prompt)
        prompt_actions.addStretch()
        prompt_layout.addLayout(prompt_actions)
        self.codex_prompt_section.setVisible(False)
        layout.addWidget(self.codex_prompt_section, 1)
        layout.addStretch()
        self._updating_keypoint_settings = False
        return panel

    def _toggle_keypoint_settings_section(self, expanded: bool) -> None:
        self.keypoint_settings_section.setVisible(expanded)
        self.keypoint_section_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def _toggle_codex_prompt_section(self, expanded: bool) -> None:
        self.codex_prompt_section.setVisible(expanded)
        self.codex_prompt_section_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def _workspace(self) -> DatasetWorkspace:
        return DatasetWorkspace(self.workspace_edit.text())

    def _selected_model(self) -> str:
        return str(self.model_selector.currentData() or "")

    def _workspace_changed(self) -> None:
        self._refresh_models()
        self._load_keypoint_settings()
        self._load_codex_prompt_settings()

    def _load_codex_prompt_settings(self) -> None:
        if not hasattr(self, "codex_prompt_edit"):
            return
        try:
            template = CodexTaskService.load_prompt_template(self._workspace().root)
            miss_template = CodexTaskService.load_prompt_template(
                self._workspace().root, review_mode=CodexTaskService.MISS_RECOVERY_REVIEW
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Codex 提示词无效", str(exc))
            return
        self.codex_prompt_edit.setPlainText(template)
        self.codex_miss_prompt_edit.setPlainText(miss_template)

    def _save_codex_prompt_settings(self) -> None:
        try:
            CodexTaskService.save_prompt_template(self._workspace().root, self.codex_prompt_edit.toPlainText())
            CodexTaskService.save_prompt_template(
                self._workspace().root,
                self.codex_miss_prompt_edit.toPlainText(),
                review_mode=CodexTaskService.MISS_RECOVERY_REVIEW,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "无法保存", str(exc))
            return
        self.process_log.addItem("两类 Codex 提示词已保存；下次双击队列任务时生效。")

    def _reset_codex_prompt_settings(self) -> None:
        CodexTaskService.reset_prompt_template(self._workspace().root)
        CodexTaskService.reset_prompt_template(
            self._workspace().root, review_mode=CodexTaskService.MISS_RECOVERY_REVIEW
        )
        self.codex_prompt_edit.setPlainText(CodexTaskService.DEFAULT_PROMPT_TEMPLATE)
        self.codex_miss_prompt_edit.setPlainText(CodexTaskService.DEFAULT_MISS_PROMPT_TEMPLATE)
        self.process_log.addItem("两类 Codex 提示词已恢复默认。")

    def _load_keypoint_settings(self) -> None:
        if not hasattr(self, "keypoint_choices"):
            return
        try:
            settings = KeypointSettingsService(self._workspace()).load()
        except ValueError as exc:
            QMessageBox.warning(self, "关键点设置无效", str(exc))
            return
        self._set_keypoint_choices(settings.selected_keypoints, settings.preset)

    def _set_keypoint_choices(self, selected_keypoints: tuple[str, ...], preset: str) -> None:
        self._updating_keypoint_settings = True
        try:
            selected = set(selected_keypoints)
            for index in range(self.keypoint_choices.count()):
                item = self.keypoint_choices.item(index)
                item.setCheckState(Qt.CheckState.Checked if item.text() in selected else Qt.CheckState.Unchecked)
            self.keypoint_preset.setCurrentText(preset if preset in PRESET_KEYPOINTS else CUSTOM_PRESET)
        finally:
            self._updating_keypoint_settings = False

    def _apply_keypoint_preset(self, preset: str) -> None:
        if self._updating_keypoint_settings or preset not in PRESET_KEYPOINTS:
            return
        self._set_keypoint_choices(PRESET_KEYPOINTS[preset], preset)

    def _keypoint_choices_changed(self, _item: QListWidgetItem) -> None:
        if self._updating_keypoint_settings:
            return
        inferred = preset_for(self._chosen_keypoints())
        self._updating_keypoint_settings = True
        try:
            self.keypoint_preset.setCurrentText(inferred or CUSTOM_PRESET)
        finally:
            self._updating_keypoint_settings = False

    def _chosen_keypoints(self) -> tuple[str, ...]:
        return tuple(
            self.keypoint_choices.item(index).text()
            for index in range(self.keypoint_choices.count())
            if self.keypoint_choices.item(index).checkState() is Qt.CheckState.Checked
        )

    def _save_keypoint_settings(self) -> None:
        selected = self._chosen_keypoints()
        if not selected:
            QMessageBox.warning(self, "至少保留一个点", "请至少选择一个关键点。")
            return
        settings = KeypointSettingsService(self._workspace()).save(
            selected, preset=self.keypoint_preset.currentText()
        )
        self._set_keypoint_choices(settings.selected_keypoints, settings.preset)
        self.process_log.addItem(f"关键点设置已保存：{settings.preset}（{len(settings.selected_keypoints)} 点）")
        self._render_current_frame()

    def _refresh_models(self) -> None:
        selected = self._selected_model() or self.requested_model_path
        project_root = Path(__file__).resolve().parents[3]
        candidate_directories = (
            project_root / "models" / "yolo",
            project_root / "models",
            Path(self.workspace_edit.text()).expanduser() / "models" / "yolo",
            Path(self.workspace_edit.text()).expanduser() / "models",
        )
        paths: dict[str, Path] = {}
        for directory in candidate_directories:
            if directory.is_dir():
                for path in directory.glob("*.pt"):
                    paths[str(path.resolve())] = path.resolve()
        if selected and Path(selected).expanduser().is_file():
            path = Path(selected).expanduser().resolve()
            paths[str(path)] = path
        self.model_selector.clear()
        for path in sorted(paths.values(), key=lambda item: item.name.lower()):
            size_mb = path.stat().st_size / (1024 * 1024)
            self.model_selector.addItem(f"{path.name}  ·  {size_mb:.1f} MB", str(path))
        if selected:
            index = self.model_selector.findData(str(Path(selected).expanduser().resolve()))
            if index >= 0:
                self.model_selector.setCurrentIndex(index)

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO pose 模型", "", "YOLO weights (*.pt)")
        if not path:
            return
        self.requested_model_path = path
        self._refresh_models()

    def _toggle_monitor(self) -> None:
        if self.monitor_enabled:
            self.monitor_enabled = False
            self.timer.stop()
            self.monitor_button.setText("开始监听 inbox")
            self._set_lamp("idle", "监听已暂停")
            return
        if not Path(self._selected_model()).is_file():
            QMessageBox.warning(self, "缺少模型", "请选择有效的本地 YOLO pose 模型文件。")
            return
        self._workspace()  # Creates the light-weight stage directories once.
        self.monitor_enabled = True
        self.monitor_button.setText("暂停监听")
        self.timer.start()
        self._set_lamp("idle", f"监听 {self._workspace().inbox_dir}")
        self._poll_inbox()

    def _poll_inbox(self) -> None:
        if not self.monitor_enabled or self.worker is not None:
            return
        self.worker = InboxWorker(self.workspace_edit.text(), self._selected_model())
        self.worker.completed.connect(self._inbox_completed)
        self.worker.failed.connect(self._inbox_failed)
        self.worker.progress.connect(self._inbox_progress)
        self.worker.batch_ready.connect(self._codex_batch_ready)
        self.worker.finished.connect(self._worker_finished)
        self._set_lamp("working", "检查 inbox；有稳定新视频时才会启动 YOLO")
        self.worker.start()

    def _inbox_completed(self, results: list) -> None:
        if results:
            for result in results:
                if result.review_batches:
                    self.process_log.addItem(
                        f"完成 {result.source_id}：{result.frames} 帧，{len(result.review_batches)} 个 Codex 批次"
                    )
                else:
                    self.process_log.addItem(
                        f"完成 {result.source_id}：{result.frames} 帧，未检测到人体；已跳过 Codex 审核"
                    )
            batch_count = sum(len(result.review_batches) for result in results)
            if batch_count:
                self._set_lamp("ready", f"YOLO 处理完成：{batch_count} 个 Codex 批次待审核")
            else:
                self._set_lamp("idle", "YOLO 处理完成：未检测到人体，未创建 Codex 任务")
            self._refresh_skill_batches()
        else:
            self._set_lamp("idle", "监听中；没有稳定的新视频")

    def _inbox_progress(self, stage: str, completed: int, total: int) -> None:
        if total:
            percentage = int(completed / total * 100)
            self._set_lamp("working", f"{stage}：{completed} / {total}（{percentage}%）")
        else:
            self._set_lamp("working", stage)

    def _codex_batch_ready(self, batch) -> None:
        self.process_log.addItem(f"Codex 批次已就绪：{batch.batch_id}（{len(batch.frame_ids)} 帧）；YOLO 继续运行")
        self._refresh_skill_batches()

    def _inbox_failed(self, message: str) -> None:
        self._set_lamp("error", f"处理失败：{message}")
        self.process_log.addItem(f"失败：{message}")

    def _worker_finished(self) -> None:
        self.worker = None

    def _set_lamp(self, state: str, text: str) -> None:
        colors = {"idle": "#8a9099", "working": "#f1b64b", "ready": "#36c275", "error": "#d95c5c"}
        self.lamp.setStyleSheet(f"background: {colors[state]}; border-radius: 9px;")
        self.monitor_status.setText(text)

    def _tab_changed(self, index: int) -> None:
        if index == 1:
            self._refresh_skill_batches()
            self.codex_status_timer.start()
        elif index == 2:
            self.codex_status_timer.stop()
            self._refresh_human_packages()
        else:
            self.codex_status_timer.stop()

    def _refresh_skill_batches(self) -> None:
        selected = self.skill_batches.currentItem()
        selected_path = selected.data(0, Qt.ItemDataRole.UserRole) if selected is not None else None
        self.skill_batches.clear()
        for manifest_path in sorted(self._workspace().review_dir.glob("*/manifest.json")):
            batch_directory = manifest_path.parent
            manifest = _read_json(manifest_path)
            status = CodexTaskService().inspect(batch_directory)
            if status.hidden:
                continue
            preparation = "故障" if status.import_failed else "已复制" if status.copied else "未复制"
            display_name = str(manifest.get("batch_id", batch_directory.name))
            if manifest.get("review_mode") == CodexTaskService.MISS_RECOVERY_REVIEW:
                display_name = f"[漏检回收] {display_name}"
            item = QTreeWidgetItem([
                display_name,
                str(status.total_frames),
                preparation,
                status.state,
                f"{status.completed_frames}/{status.total_frames}",
                "导入故障" if status.import_failed else "已导入" if status.imported else "待导入",
            ])
            item.setData(0, Qt.ItemDataRole.UserRole, str(batch_directory))
            self._set_queue_status_color(
                item, 2, "#d95c5c" if status.import_failed else "#36c275" if status.copied else "#f1b64b"
            )
            self._set_queue_status_color(item, 3, {
                "未开始": "#f1b64b", "已开始": "#4da3ff", "已结束": "#36c275", "故障": "#d95c5c",
            }[status.state])
            self._set_queue_status_color(
                item, 5, "#d95c5c" if status.import_failed else "#36c275" if status.imported else "#f1b64b"
            )
            self.skill_batches.addTopLevelItem(item)
            delete_button = QPushButton("删除")
            delete_button.setToolTip("删除本批次的 images、prelabels、Codex 输出和状态文件；不会删除人工审核包。")
            delete_button.clicked.connect(lambda _checked=False, path=batch_directory: self._delete_codex_batch(path))
            self.skill_batches.setItemWidget(item, 6, delete_button)
            hide_button = QPushButton("隐藏")
            hide_button.setToolTip("导入完成后，将该批次从本队列隐藏，不删除文件。")
            hide_button.setEnabled(status.imported)
            hide_button.clicked.connect(lambda _checked=False, path=batch_directory: self._hide_codex_batch(path))
            self.skill_batches.setItemWidget(item, 7, hide_button)
            if str(manifest_path.parent) == selected_path:
                self.skill_batches.setCurrentItem(item)

    @staticmethod
    def _set_queue_status_color(item: QTreeWidgetItem, column: int, color: str) -> None:
        item.setForeground(column, QColor(color))

    def _refresh_selected_task_status(self) -> None:
        self._refresh_skill_batches()

    def _copy_codex_prompt(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        batch_directory = Path(item.data(0, Qt.ItemDataRole.UserRole))
        prompt = CodexTaskService().prepare_prompt(batch_directory)
        QApplication.clipboard().setText(prompt)
        self.skill_hint.setText("提示词已复制。请粘贴到 Codex；状态将只检查此任务的 images/ 与 codex_output/。")
        self._refresh_skill_batches()

    def _hide_codex_batch(self, batch_directory: Path) -> None:
        status = CodexTaskService().inspect(batch_directory)
        if not status.imported:
            QMessageBox.information(self, "尚未完成", "只有结果已自动导入的任务可以隐藏。")
            return
        CodexTaskService().mark_hidden(batch_directory)
        self.process_log.addItem(f"已隐藏 Codex 批次：{batch_directory.name}")
        self._refresh_skill_batches()

    def _delete_codex_batch(self, batch_directory: Path) -> None:
        batch_directory = batch_directory.resolve()
        review_dir = self._workspace().review_dir.resolve()
        if batch_directory.parent != review_dir:
            QMessageBox.critical(self, "拒绝删除", "只能删除当前工程 review_batches 中的直接子目录。")
            return
        confirmation = QMessageBox.question(
            self,
            "删除 Codex 批次",
            f"删除 {batch_directory.name} 的审核处理文件？\n\n"
            "会删除 images、prelabels、Codex 输出和状态文件；不会删除已经生成的人工审核包。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation is not QMessageBox.StandardButton.Yes:
            return
        try:
            shutil.rmtree(batch_directory)
        except OSError as exc:
            QMessageBox.critical(self, "删除失败", str(exc))
            return
        self.process_log.addItem(f"已删除 Codex 批次处理文件：{batch_directory.name}")
        self._refresh_skill_batches()

    def _auto_import_ready_corrections(self) -> None:
        """Check one known final filename per batch; never walk image trees or the wider disk."""
        workspace = self._workspace()
        task_service = CodexTaskService()
        imported_any = False
        for manifest_path in workspace.review_dir.glob("*/manifest.json"):
            batch_directory = manifest_path.parent
            corrections = task_service.pending_corrections(batch_directory)
            if corrections is None:
                continue
            try:
                result = CorrectionManifestImporter(workspace).import_file(batch_directory, corrections)
            except Exception as exc:
                task_service.mark_import_failure(batch_directory, corrections)
                self.process_log.addItem(f"Codex 结果未导入：{batch_directory.name}（{exc}）")
                continue
            task_service.mark_imported(batch_directory, corrections)
            if result.batch_completed:
                shutil.rmtree(batch_directory)
                self.process_log.addItem(f"Codex 漏检回收已自动拒绝 {result.auto_rejected} 帧并清理：{batch_directory.name}")
            elif result.human_review_package is not None:
                self.process_log.addItem(
                    f"已自动导入 Codex 结果：{batch_directory.name} → {result.human_review_package.name}"
                )
            else:
                self.process_log.addItem(f"已自动导入 Codex 结果：{batch_directory.name}")
            imported_any = True
        if imported_any:
            self._refresh_skill_batches()
            self._refresh_human_packages()

    def _refresh_human_packages(self) -> None:
        selected = self.human_frames.currentItem()
        selected_key = selected.data(Qt.ItemDataRole.UserRole) if selected is not None else None
        self.human_frames.clear()
        self.current_package = None
        self.current_manifest = None
        self.current_frame = None
        workspace = self._workspace()
        review_service = HumanReviewService(workspace)
        for manifest_path in sorted(workspace.human_review_dir.glob("*/manifest.json")):
            manifest = _read_json(manifest_path)
            for frame in list(manifest.get("frames", [])):
                if not frame.get("human_final_revision_id"):
                    continue
                try:
                    review_service.promote_existing_final(manifest_path.parent, frame["frame_id"])
                except Exception as exc:
                    self.process_log.addItem(f"旧版人工审核迁移失败：{frame['frame_id']}（{exc}）")
            if not manifest_path.is_file():
                continue
            manifest = _read_json(manifest_path)
            for frame in manifest.get("frames", []):
                if frame.get("human_final_revision_id"):
                    continue
                key = (str(manifest_path.parent), frame["frame_id"])
                item = QListWidgetItem(f"{frame['frame_id']} · {manifest.get('source_batch_id', manifest_path.parent.name)}")
                item.setData(Qt.ItemDataRole.UserRole, key)
                self.human_frames.addItem(item)
                if key == selected_key:
                    self.human_frames.setCurrentItem(item)
        if self.human_frames.currentItem() is None and self.human_frames.count():
            self.human_frames.setCurrentRow(0)
        if not self.human_frames.count():
            self.canvas.setPixmap(QPixmap())
            self.canvas.setText("没有待人工审核的帧")
            self.frame_status.setText("当前没有待人工审核的帧")

    def _load_human_frame(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None:
            return
        package_path, frame_id = current.data(Qt.ItemDataRole.UserRole)
        self.current_package = Path(package_path)
        self.current_manifest = _read_json(self.current_package / "manifest.json")
        self.current_frame = next(frame for frame in self.current_manifest["frames"] if frame["frame_id"] == frame_id)
        self.keep_prelabel_button.setEnabled(
            self.current_manifest.get("review_mode") != CodexTaskService.MISS_RECOVERY_REVIEW
        )
        self.manual_points = {}
        self._render_current_frame()

    def _render_current_frame(self) -> None:
        if self.current_frame is None or self.current_package is None:
            return
        annotations: list[tuple[FrameAnnotation, QColor]] = []
        prelabel = self.current_frame.get("prelabel")
        proposal = self.current_frame.get("codex_proposal")
        final = self.current_frame.get("human_final")
        selected_keypoints = self._current_package_keypoints()
        if prelabel:
            annotations.append((filter_annotation(annotation_from_dict(prelabel), selected_keypoints), QColor("#ff9d2e")))
        if proposal:
            annotations.append((filter_annotation(annotation_from_dict(proposal), selected_keypoints), QColor("#32c779")))
        if final:
            annotations.append((filter_annotation(annotation_from_dict(final), selected_keypoints), QColor("#4da3ff")))
        if self.manual_points:
            base = filter_annotation(annotation_from_dict(proposal or prelabel), selected_keypoints)
            annotations.append((
                FrameAnnotation(
                    frame_id=base.frame_id, image_path=base.image_path, bbox=base.bbox,
                    points={**base.points, **self.manual_points}, status=AnnotationStatus.CORRECTED,
                    person_index=base.person_index, reason="pending manual edits",
                ),
                QColor("#4da3ff"),
            ))
        self.canvas.set_frame(str(self.current_package / self.current_frame["image"]), annotations)
        has_model_points = any(
            value and value.get("bbox") is not None
            for value in (prelabel, proposal)
        )
        if final:
            summary = "已有最终决定"
        elif not has_model_points:
            summary = "YOLO/Codex 未检测到可用人体"
        else:
            summary = "待人工确认"
        self.frame_status.setText(f"{self.current_frame['frame_id']} · {summary}")

    def _current_package_keypoints(self) -> tuple[str, ...]:
        if self.current_manifest and self.current_manifest.get("selected_keypoints"):
            return tuple(self.current_manifest["selected_keypoints"])
        return KeypointSettingsService(self._workspace()).load().selected_keypoints

    def _move_dragged_point(self, name: str, x: float, y: float) -> None:
        if self.current_frame is None:
            return
        self.manual_points[name] = Keypoint(x=x, y=y, visibility=Visibility.VISIBLE, reason="human dragged point")
        self._render_current_frame()
        self.frame_status.setText(f"已拖动 {name} 到 ({x:.3f}, {y:.3f})；点击“保存手动点位”提交。")

    def _save_human_decision(self, decision: str) -> None:
        if self.current_package is None or self.current_frame is None:
            QMessageBox.information(self, "选择帧", "请先选择需要审核的帧。")
            return
        try:
            result = HumanReviewService(self._workspace()).save(
                self.current_package,
                self.current_frame["frame_id"],
                decision=decision,
                point_overrides=self.manual_points,
            )
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        self.manual_points = {}
        self.process_log.addItem(f"人工审核已完成：{result.annotation.frame_id} → {result.final_directory}")
        self._refresh_human_packages()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(workspace: str | None = None, model: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = DesktopWindow(workspace, model)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
