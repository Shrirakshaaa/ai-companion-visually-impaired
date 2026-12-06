"""Unit tests for OCR text normalization, bus schedule parsing, and warnings."""

from __future__ import annotations

import unittest

from ai_companion.config import OCRConfig
from ai_companion.vision.camera import FramePacket
from ai_companion.vision.ocr_engine import (
    OCREngine,
    SimulatedOCRBackend,
    clean_ocr_text,
    extract_bus_and_transit_info,
)


class TestOCREngine(unittest.TestCase):
    def test_clean_ocr_text_normalizes_whitespace_and_control_chars(self) -> None:
        raw = "  Departures\t\tPlat   \n\n  11:45   Bus\x0c  On time  \n"
        self.assertEqual(clean_ocr_text(raw), "Departures Plat\n11:45 Bus On time")

    def test_extract_bus_and_transit_info(self) -> None:
        sample = (
            "Welcome to Central Station\n"
            "11:45 Exeter St David's Bus On time\n"
            "Route 500E\n"
            "335E\n"
            "Coffee shop open"
        )
        routes = extract_bus_and_transit_info(sample)
        self.assertEqual(
            routes,
            [
                "11:45 Exeter St David's Bus On time",
                "Route 500E",
                "335E",
            ],
        )

    def test_ocr_engine_read_flags_low_light(self) -> None:
        engine = OCREngine(OCRConfig(), backend=SimulatedOCRBackend())
        packet = FramePacket(
            frame=None,
            width=640,
            height=480,
            source="test",
            metadata={"simulated_text": "EXIT ONLY", "mean_brightness": 40.0},
        )
        res = engine.read(packet)
        self.assertEqual(res.cleaned_text, "EXIT ONLY")
        self.assertIsNotNone(res.lighting_warning)
        self.assertEqual(res.backend, "simulated")


if __name__ == "__main__":
    unittest.main()
