"""Serialization helpers for immutable annotation revisions."""

from __future__ import annotations

from typing import Any

from .annotations import (
    AnnotationRevision,
    AnnotationStatus,
    FrameAnnotation,
    Keypoint,
    RevisionKind,
    Visibility,
)


def annotation_to_dict(annotation: FrameAnnotation) -> dict[str, Any]:
    return {
        "frame_id": annotation.frame_id,
        "image_path": annotation.image_path,
        "bbox": list(annotation.bbox) if annotation.bbox is not None else None,
        "points": {
            name: {
                "x": point.x,
                "y": point.y,
                "visibility": int(point.visibility),
                "reason": point.reason,
            }
            for name, point in annotation.points.items()
        },
        "status": annotation.status.value,
        "person_index": annotation.person_index,
        "reason": annotation.reason,
    }


def annotation_from_dict(payload: dict[str, Any]) -> FrameAnnotation:
    points = {
        name: Keypoint(
            x=point.get("x"),
            y=point.get("y"),
            visibility=Visibility(int(point.get("visibility", 0))),
            reason=point.get("reason"),
        )
        for name, point in payload.get("points", {}).items()
    }
    bbox = payload.get("bbox")
    return FrameAnnotation(
        frame_id=payload["frame_id"],
        image_path=payload["image_path"],
        bbox=tuple(bbox) if bbox is not None else None,
        points=points,
        status=AnnotationStatus(payload.get("status", AnnotationStatus.NEEDS_HUMAN_REVIEW.value)),
        person_index=int(payload.get("person_index", 0)),
        reason=payload.get("reason"),
    )


def revision_to_dict(revision: AnnotationRevision) -> dict[str, Any]:
    return {
        "revision_id": revision.revision_id,
        "kind": revision.kind.value,
        "annotation": annotation_to_dict(revision.annotation),
        "author": revision.author,
        "parent_revision_id": revision.parent_revision_id,
        "created_at": revision.created_at.isoformat(),
    }


def revision_from_dict(payload: dict[str, Any]) -> AnnotationRevision:
    from datetime import datetime

    return AnnotationRevision(
        revision_id=payload["revision_id"],
        kind=RevisionKind(payload["kind"]),
        annotation=annotation_from_dict(payload["annotation"]),
        author=payload["author"],
        parent_revision_id=payload.get("parent_revision_id"),
        created_at=datetime.fromisoformat(payload["created_at"]),
    )
