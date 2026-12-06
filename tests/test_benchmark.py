"""Tests for the reproducible benchmark harness."""

from __future__ import annotations

import unittest

from scripts.benchmark import evaluate_intent_router, evaluate_transit_parser, run_benchmark


class TestBenchmarkHarness(unittest.TestCase):
    def test_intent_and_transit_benchmarks_perfect_on_fixtures(self) -> None:
        intent = evaluate_intent_router()
        transit = evaluate_transit_parser()
        self.assertEqual(intent["accuracy"], 1.0)
        self.assertEqual(transit["f1"], 1.0)

    def test_run_benchmark_returns_all_stages(self) -> None:
        report = run_benchmark(iterations=10)
        self.assertEqual(report["iterations"], 10)
        stages = {row["stage"] for row in report["latency"]}  # type: ignore[index]
        self.assertEqual(
            stages,
            {"ocr_read", "bus_parser", "object_detect", "face_id", "ultrasonic", "full_scan"},
        )


if __name__ == "__main__":
    unittest.main()
