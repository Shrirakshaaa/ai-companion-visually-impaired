"""Unit tests for spatial object detection and speech prioritization."""

from __future__ import annotations

import unittest

from ai_companion.config import ObjectDetectionConfig
from ai_companion.vision.camera import FramePacket
from ai_companion.vision.object_detector import (
    ObjectDetector,
    SimulatedObjectDetectorBackend,
    compute_spatial_hint,
    format_detections_for_speech,
)


class TestObjectDetector(unittest.TestCase):
    def test_compute_spatial_hint(self) -> None:
        self.assertEqual(compute_spatial_hint((20, 0, 120, 100), 640), "on your left")
        self.assertEqual(compute_spatial_hint((260, 0, 380, 100), 640), "ahead")
        self.assertEqual(compute_spatial_hint((500, 0, 620, 100), 640), "on your right")

    def test_detector_filters_confidence_and_sorts_by_priority(self) -> None:
        cfg = ObjectDetectionConfig(confidence_threshold=0.5, max_detections=2)
        detector = ObjectDetector(cfg, backend=SimulatedObjectDetectorBackend())
        packet = FramePacket(
            frame=None,
            width=640,
            height=480,
            source="test",
            metadata={
                "simulated_objects": [
                    {"label": "chair", "confidence": 0.95, "bbox": [480, 200, 600, 400]},
                    {"label": "bus", "confidence": 0.75, "bbox": [250, 100, 400, 350]},
                    {"label": "bottle", "confidence": 0.30, "bbox": [10, 10, 40, 60]},
                ]
            },
        )
        detections = detector.detect(packet)
        self.assertEqual(len(detections), 2)
        # Bus (priority 1) must rank ahead of chair (priority 3)
        self.assertEqual(detections[0].label, "bus")
        self.assertEqual(detections[0].position_hint, "ahead")
        self.assertEqual(detections[1].label, "chair")
        self.assertEqual(detections[1].position_hint, "on your right")

        spoken = format_detections_for_speech(detections)
        self.assertIn("bus ahead", spoken)
        self.assertIn("chair on your right", spoken)


if __name__ == "__main__":
    unittest.main()
