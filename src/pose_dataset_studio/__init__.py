"""Pose Dataset Studio: local-first preparation of YOLO pose datasets."""

from .domain.annotations import COCO17_KEYPOINTS, AnnotationRevision, FrameAnnotation, Keypoint

__all__ = ["AnnotationRevision", "COCO17_KEYPOINTS", "FrameAnnotation", "Keypoint"]
