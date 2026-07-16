"""Command-line entry points for local dataset preparation before the desktop UI exists."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .services.import_service import DatasetWorkspace
from .services.keypoint_settings_service import KeypointSettingsService
from .services.correction_service import CorrectionManifestImporter
from .services.pipeline_service import DatasetPipeline
from .services.prelabel_service import LocalYoloPrelabeler
from .services.review_batch_service import ReviewBatchBuilder


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a local YOLO pose annotation dataset.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_video = subparsers.add_parser("import-video", help="Register a local video and extract frames.")
    import_video.add_argument("--workspace", required=True)
    import_video.add_argument("--video", required=True)
    import_video.add_argument("--sample-fps", type=float, default=2.0)
    import_video.add_argument("--start-ms", type=int, default=0)
    import_video.add_argument("--end-ms", type=int)

    import_images = subparsers.add_parser("import-images", help="Copy a local image folder into the workspace.")
    import_images.add_argument("--workspace", required=True)
    import_images.add_argument("--images", required=True)

    prelabel = subparsers.add_parser("prelabel", help="Create append-only local YOLO pose prelabels.")
    prelabel.add_argument("--workspace", required=True)
    prelabel.add_argument("--source-id", required=True)
    prelabel.add_argument("--model", required=True)
    prelabel.add_argument("--confidence", type=float, default=0.20)
    prelabel.add_argument("--keypoint-confidence", type=float, default=0.20)
    prelabel.add_argument("--image-size", type=int, default=1280)

    batches = subparsers.add_parser("create-review-batches", help="Create contact sheets and review manifests.")
    batches.add_argument("--workspace", required=True)
    batches.add_argument("--source-id", required=True)
    batches.add_argument("--batch-size", type=int, default=24)
    batches.add_argument("--minimum-difference", type=float, default=4.0)

    prepare_video = subparsers.add_parser(
        "prepare-video", help="Run the local video-to-Skill-review pipeline for one video."
    )
    prepare_video.add_argument("--workspace", required=True)
    prepare_video.add_argument("--video", required=True)
    prepare_video.add_argument("--model", required=True)
    prepare_video.add_argument("--sample-fps", type=float, default=2.0)
    prepare_video.add_argument("--batch-size", type=int, default=24)
    prepare_video.add_argument("--minimum-difference", type=float, default=4.0)

    process_inbox = subparsers.add_parser(
        "process-inbox", help="Process every new local video placed in <workspace>/inbox."
    )
    process_inbox.add_argument("--workspace", required=True)
    process_inbox.add_argument("--model", required=True)
    process_inbox.add_argument("--sample-fps", type=float, default=2.0)
    process_inbox.add_argument("--batch-size", type=int, default=24)
    process_inbox.add_argument("--minimum-difference", type=float, default=4.0)

    watch_inbox = subparsers.add_parser(
        "watch-inbox", help="Keep watching <workspace>/inbox and prepare each newly added video."
    )
    watch_inbox.add_argument("--workspace", required=True)
    watch_inbox.add_argument("--model", required=True)
    watch_inbox.add_argument("--sample-fps", type=float, default=2.0)
    watch_inbox.add_argument("--batch-size", type=int, default=24)
    watch_inbox.add_argument("--minimum-difference", type=float, default=4.0)
    watch_inbox.add_argument("--poll-seconds", type=float, default=5.0)
    watch_inbox.add_argument("--settle-seconds", type=float, default=10.0)

    import_corrections = subparsers.add_parser(
        "import-corrections", help="Import a review-pose-labels manifest and prepare final human review."
    )
    import_corrections.add_argument("--workspace", required=True)
    import_corrections.add_argument("--batch", required=True)
    import_corrections.add_argument("--corrections", required=True)

    desktop = subparsers.add_parser("desktop", help="Open the persistent local monitoring and human-review window.")
    desktop.add_argument("--workspace", required=True)
    desktop.add_argument("--model")

    args = parser.parse_args()
    if args.command == "desktop":
        from .app.desktop import main as desktop_main

        return desktop_main(args.workspace, args.model)
    workspace = DatasetWorkspace(args.workspace)
    if args.command == "import-video":
        source = workspace.import_video(args.video)
        frames = workspace.extract_video_frames(
            source.source_id,
            sample_fps=args.sample_fps,
            start_ms=args.start_ms,
            end_ms=args.end_ms,
        )
        _print({"source_id": source.source_id, "frames": len(frames), "workspace": str(workspace.root)})
        return 0
    if args.command == "import-images":
        source = workspace.import_image_folder(args.images)
        count = len(workspace.repository.frames_for_source(source.source_id))
        _print({"source_id": source.source_id, "frames": count, "workspace": str(workspace.root)})
        return 0
    if args.command == "prelabel":
        revisions = LocalYoloPrelabeler(
            args.model,
            confidence=args.confidence,
            keypoint_confidence=args.keypoint_confidence,
            image_size=args.image_size,
            keypoint_names=KeypointSettingsService(workspace).load().selected_keypoints,
        ).prelabel_source(workspace, args.source_id)
        detected = sum(revision.annotation.bbox is not None for revision in revisions)
        _print({"source_id": args.source_id, "prelabels": len(revisions), "detected": detected})
        return 0
    if args.command == "create-review-batches":
        created = ReviewBatchBuilder(workspace).create(
            args.source_id,
            batch_size=args.batch_size,
            minimum_difference=args.minimum_difference,
        )
        _print(
            {
                "source_id": args.source_id,
                "batches": [{"batch_id": batch.batch_id, "frames": len(batch.frame_ids), "path": str(batch.directory)} for batch in created],
            }
        )
        return 0
    if args.command == "prepare-video":
        result = DatasetPipeline(workspace).process_video(
            args.video,
            model_path=args.model,
            sample_fps=args.sample_fps,
            batch_size=args.batch_size,
            minimum_difference=args.minimum_difference,
        )
        _print(_pipeline_payload(result))
        return 0
    if args.command == "process-inbox":
        results = DatasetPipeline(workspace).process_inbox(
            model_path=args.model,
            sample_fps=args.sample_fps,
            batch_size=args.batch_size,
            minimum_difference=args.minimum_difference,
        )
        _print({"inbox": str(workspace.inbox_dir), "processed": [_pipeline_payload(result) for result in results]})
        return 0
    if args.command == "watch-inbox":
        if args.poll_seconds <= 0:
            raise ValueError("poll-seconds must be positive")
        if args.settle_seconds < 0:
            raise ValueError("settle-seconds must not be negative")
        pipeline = DatasetPipeline(workspace)
        while True:
            results = pipeline.process_inbox(
                model_path=args.model,
                sample_fps=args.sample_fps,
                batch_size=args.batch_size,
                minimum_difference=args.minimum_difference,
                min_age_seconds=args.settle_seconds,
            )
            if results:
                _print({"inbox": str(workspace.inbox_dir), "processed": [_pipeline_payload(result) for result in results]})
            time.sleep(args.poll_seconds)
    if args.command == "import-corrections":
        result = CorrectionManifestImporter(workspace).import_file(args.batch, args.corrections)
        _print(
            {
                "batch_id": result.batch_id,
                "codex_proposals": result.imported,
                "auto_rejected": result.auto_rejected,
                "human_review_package": str(result.human_review_package) if result.human_review_package else None,
            }
        )
        if result.batch_completed:
            shutil.rmtree(Path(args.batch).expanduser().resolve())
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


def _print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _pipeline_payload(result) -> dict:
    return {
        "source_id": result.source_id,
        "frames": result.frames,
        "prelabels_created": result.prelabels_created,
        "yolo_precheck": str(result.yolo_package),
        "skill_review_batches": [
            {"batch_id": batch.batch_id, "frames": len(batch.frame_ids), "path": str(batch.directory)}
            for batch in result.review_batches
        ],
    }


if __name__ == "__main__":
    raise SystemExit(main())
