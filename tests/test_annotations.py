import unittest

from pose_dataset_studio.domain.annotations import (
    AnnotationStatus,
    FrameAnnotation,
    Keypoint,
    Visibility,
)


class AnnotationContractTest(unittest.TestCase):
    def test_yolo_line_contains_coco17_triplets(self):
        annotation = FrameAnnotation(
            frame_id="video_000001",
            image_path="images/video_000001.jpg",
            bbox=(0.5, 0.5, 0.4, 0.6),
            points={"left_hip": Keypoint(0.4, 0.7, Visibility.VISIBLE)},
            status=AnnotationStatus.CORRECTED,
        )

        values = annotation.yolo_line().split()

        self.assertEqual(len(values), 5 + 17 * 3)
        left_hip_offset = 5 + 11 * 3
        self.assertEqual(values[left_hip_offset:left_hip_offset + 3], ["0.400000", "0.700000", "2"])

    def test_unknown_point_cannot_contain_coordinates(self):
        with self.assertRaises(ValueError):
            Keypoint(0.3, 0.4, Visibility.UNKNOWN)

    def test_unknown_project_specific_keypoint_is_rejected(self):
        with self.assertRaises(ValueError):
            FrameAnnotation(
                frame_id="frame",
                image_path="frame.jpg",
                bbox=(0.5, 0.5, 0.4, 0.4),
                points={"torso_center": Keypoint(0.5, 0.5, Visibility.VISIBLE)},
            )
