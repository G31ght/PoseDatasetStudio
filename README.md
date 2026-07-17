# Pose Dataset Studio

Local-first desktop tooling for preparing, reviewing, and exporting human-pose datasets for YOLO pose training.

This is intentionally independent from OSR Telepresence Companion. It never imports its runtime modules. The only handoff is an exported YOLO pose dataset and a trained `.pt` model.

## Implemented preparation workflow

1. Import locally supplied videos or image folders.
2. Sample diverse frames and remove near duplicates.
3. Pre-label frames with a local YOLO pose model.
4. Create review batches with immutable source labels and audit metadata.
5. Export batches for Codex-assisted review and import its correction manifest.
6. Create a separate package for final human confirmation.

The final YOLO train/validation/test export remains a future milestone.

The complete workflow is available through the desktop UI; the same operations can also be run from the command line:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade 'ultralytics>=8.4.80,<8.5'

PYTHONPATH=src .venv/bin/python -m pose_dataset_studio.cli import-video \
  --workspace workspace --video /path/to/local-video.mp4 --sample-fps 2

PYTHONPATH=src .venv/bin/python -m pose_dataset_studio.cli prelabel \
  --workspace workspace --source-id <source-id> --model /path/to/yolo26x-pose.pt

PYTHONPATH=src .venv/bin/python -m pose_dataset_studio.cli create-review-batches \
  --workspace workspace --source-id <source-id> --batch-size 80
```

For the three-stage workflow, create a workspace and place local videos in its `inbox/` folder. Start the watcher once:

```bash
PYTHONPATH=src .venv/bin/python -m pose_dataset_studio.cli watch-inbox \
  --workspace workspace --model /path/to/yolo26x-pose.pt
```

It waits ten seconds after a video was last modified (avoiding half-copied files), processes each new video once, and creates three separate local stages. After the pipeline succeeds, it removes the original inbox video to save space; extracted frames remain available for review and export.

```text
workspace/yolo_precheck/<source-id>/       sampled frames + YOLO labels
workspace/review_batches/<batch-id>/       <=24-frame Skill review package
workspace/human_review/<batch-id>-<id>/    prelabel + Skill proposal for final review
```

Each Skill review batch contains `images/`, `prelabels/`, `contact_sheet.jpg`, and `manifest.json`. Supply that directory to `$review-pose-labels` and save its final result as `codex_output/corrections.json`; the desktop app detects and imports it automatically. The command below remains available only as a recovery fallback:

```bash
PYTHONPATH=src .venv/bin/python -m pose_dataset_studio.cli import-corrections \
  --workspace workspace \
  --batch workspace/review_batches/<batch-id> \
  --corrections /path/to/corrections.json
```

The imported result is saved as an append-only `codex_proposal`; source YOLO labels are never overwritten. The generated package is immediately available in the desktop human-review page for final approval.

Human review is a flat per-frame queue rather than a batch workflow. Confirming a frame writes its immutable final revision and training-ready image/label pair to `exports/final_review/`, then removes that frame's human-review and Codex-batch working copies. When the final frame from a Codex batch is confirmed, the remaining batch directory is removed automatically. The original `frames/` archive and SQLite history remain available for traceability.

The **历史** button in human review keeps the five most recent undo snapshots. Undoing one returns it to the review queue and removes only its current final export; expiry of an undo snapshot never removes confirmed training data.

## Desktop workflow

The desktop window stays open while it watches only the immediate contents of `workspace/inbox/` every five seconds. It does not recursively scan frames, review batches, or unrelated files. Its status light becomes green when a video is ready for Codex review.

```bash
PYTHONPATH=src .venv/bin/python -m pose_dataset_studio.cli desktop \
  --workspace workspace --model /path/to/yolo26x-pose.pt
```

The desktop workflow samples one frame every two seconds by default. Change **设置 → 视频抽帧设置** before placing a new video in `inbox/`; the setting applies only to newly processed videos, so existing review work is never re-extracted or removed.

Place local YOLO pose `.pt` weights in `models/yolo/` (see [`models/README.md`](models/README.md)). Model weights are deliberately not versioned or uploaded with this project. The model selector discovers only the project `models/` directory and the selected workspace's `models/` directory; it never searches the whole disk. **Choose file** can be used for a model stored elsewhere.

Double-click a completed item in the **Codex queue** tab to copy its prompt. The **Human review** tab overlays YOLO labels (orange outer rings), Codex suggestions (green inner rings), and final human labels (blue). A reviewer can accept the Codex suggestion, keep the YOLO label, reject the frame, or drag a visible keypoint directly before saving a manual correction.

Frames where YOLO does not detect a person remain in the local `frames/` archive and are excluded from the YOLO precheck package.

YOLO misses are also published as separate **漏检回收** Codex batches. Codex either returns `reject_frame` (the program keeps only a small rejection audit record and clears working files) or creates a normalized `bbox` and the selected keypoints from scratch for human approval. Final annotation JSON includes `review_mode: yolo_miss_recovery` as sidecar metadata for later error analysis; the YOLO label itself remains standard COCO-17.

Use **关键点设置** to select the pose joints that the project needs. The default preset, **躯干主体**, retains `left_shoulder`, `right_shoulder`, `left_hip`, `right_hip`, `left_knee`, and `right_knee`; **全身 COCO-17** and a custom selection are also available. The choice is saved in `workspace/keypoint_settings.json`, limits new YOLO prelabels and Codex instructions, and is copied into each new review manifest so an in-progress review keeps a stable scope.

The **设置** page also contains an editable **Codex 提示词** section. Its workspace-local override is saved as `workspace/codex_prompt.txt`; use `{batch_directory}`, `{output_directory}`, `{selected_keypoints}`, and `{keypoint_instruction}` to keep dynamic task information in a custom prompt.

## Non-goals

- Downloading or scraping videos from third-party services.
- Sending images to a remote service automatically.
- Training a model in the first milestone.

## Initial decisions

- Annotation schema: COCO-17 keypoints with YOLO `kpt_shape: [17, 3]`.
- Target: one selected primary person per frame in v1.
- Visibility: `0` unknown/not labelled, `1` reliably inferred behind occlusion, `2` visibly located.
- Review: prelabels, Codex correction suggestions, and final human labels remain separate revisions.

See [architecture.md](docs/architecture.md) for the durable data contract and milestones.
