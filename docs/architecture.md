# Architecture

## Design principles

- Keep all source media and model inference local.
- Preserve original model labels; never overwrite them during review.
- Treat an accepted annotation as a versioned human decision, not as an inference result.
- Split training, validation, and test data by source video, never by individual frame.
- Export standard YOLO pose assets so training can move to another machine without this application.

## Data lifecycle

```text
local video/image folder
  -> sampled frame
  -> YOLO prelabel
  -> Codex review proposal
  -> human-approved annotation
  -> versioned YOLO train/val/test export
```

## Project layout

```text
pose_dataset_studio/
  app/                  desktop UI and controllers
  domain/               frame, annotation, revision, and dataset contracts
  services/             import, sampling, prelabel, review, export
  storage/              SQLite metadata and on-disk asset management
  training/             export and future local training launchers
tests/
workspace/              user data, ignored by Git
```

## Annotation revisions

Every frame has a stable `frame_id` and at most one selected primary person in v1.

1. `prelabel`: Raw YOLO detection and model metadata.
2. `codex_proposal`: Imported correction manifest; never final by itself.
3. `human_final`: User-confirmed points and rejection reason where relevant.

Each revision records its author, timestamp, source revision, and changed points. A final export uses only `human_final` records with status `accept` or `corrected`.

## Required milestones

### M1: Dataset foundation

- Create a standalone Python package and workspace layout.
- Import images/videos and register source metadata.
- Extract frames with timestamped IDs.
- Store COCO-17 labels and revision metadata.

### M2: Local prelabel and review preparation

- Run a selected local YOLO pose model. Implemented through `LocalYoloPrelabeler`.
- Select one target person consistently. Implemented through the continuous primary-person selector.
- Sample by motion and scene diversity, with duplicate rejection. Initial frame-difference filter implemented; richer scene clustering comes later.
- Generate contact sheets, a manifest, and YOLO prelabels for review batches. Implemented through `ReviewBatchBuilder`.

### M3: Human review loop

- Import `corrections.json` created by `$review-pose-labels`. Implemented as append-only `codex_proposal` revisions plus a separate human-review package.
- Show original, prelabel, proposal, and final points distinctly. Implemented in the desktop human-review page.
- Support accepting the proposal, retaining the YOLO label, placing a corrected point, and rejecting a frame. Point drag, hide/restore, undo, and richer frame-level audit reasons remain future refinements.

### M4: Training export

- Split by source video.
- Produce standard YOLO images, labels, and `dataset.yaml`.
- Generate a dataset report: counts, visibility distribution, source split, and rejected-frame rate.

## Defaults needing later validation

- Use COCO-17, rather than a custom keypoint schema, to preserve pretrained YOLO transfer learning.
- Prefer 2 fps candidate extraction plus scene/motion diversity selection over extracting every frame.
- Skill review batches contain at most 24 frames, matching the visual-review limit.
- Use a heavier local model for prelabels when preparing an offline dataset; this does not constrain runtime OSR model choice.
