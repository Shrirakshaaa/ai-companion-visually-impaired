"""Unit tests for image preprocessing helpers and lighting diagnostics."""

from __future__ import annotations

import unittest

from ai_companion.vision.preprocessing import (
    ImagePreprocessor,
    compute_resize_dimensions,
    estimate_lighting_condition,
)


class TestPreprocessing(unittest.TestCase):
    def test_estimate_lighting_condition(self) -> None:
        self.assertEqual(estimate_lighting_condition(30.0), "low_light")
        self.assertEqual(estimate_lighting_condition(128.0), "normal")
        self.assertEqual(estimate_lighting_condition(240.0), "overexposed")

    def test_compute_resize_dimensions_preserves_aspect_ratio(self) -> None:
        self.assertEqual(compute_resize_dimensions(640, 480, 1280), (1280, 960))
        self.assertEqual(compute_resize_dimensions(1024, 768, 1024), (1024, 768))

    def test_compute_resize_dimensions_rejects_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            compute_resize_dimensions(0, 480)

    def test_preprocessor_simulated_low_light(self) -> None:
        prep = ImagePreprocessor()
        result = prep.process(None, simulated_brightness=45.0)
        self.assertEqual(result.lighting_condition, "low_light")
        self.assertEqual(result.brightness_score, 45.0)
        self.assertIn("simulated_passthrough", result.steps_applied)


if __name__ == "__main__":
    unittest.main()
