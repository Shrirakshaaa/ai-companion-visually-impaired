"""Unit tests for local facial recognition formatting and simulation."""

from __future__ import annotations

import unittest

from ai_companion.config import FaceRecognitionConfig
from ai_companion.vision.camera import FramePacket
from ai_companion.vision.face_recognizer import (
    FaceRecognizer,
    SimulatedFaceBackend,
    format_face_matches_for_speech,
)


class TestFaceRecognizer(unittest.TestCase):
    def test_known_and_unknown_faces(self) -> None:
        recognizer = FaceRecognizer(FaceRecognitionConfig(), backend=SimulatedFaceBackend())
        packet = FramePacket(
            frame=None,
            width=640,
            height=480,
            source="test",
            metadata={
                "simulated_faces": [
                    {"name": "Bharati", "confidence": 0.91},
                    {"name": "Unknown", "confidence": 0.60},
                ]
            },
        )
        matches = recognizer.recognize(packet)
        self.assertEqual(len(matches), 2)
        self.assertTrue(matches[0].is_known)
        self.assertFalse(matches[1].is_known)
        summary = format_face_matches_for_speech(matches)
        self.assertEqual(summary, "Recognized Bharati. 1 unfamiliar person nearby.")

    def test_no_faces_detected(self) -> None:
        self.assertEqual(format_face_matches_for_speech([]), "No faces detected in view.")


if __name__ == "__main__":
    unittest.main()
