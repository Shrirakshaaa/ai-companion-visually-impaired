"""Reproducible latency and accuracy benchmark harness for AI Companion.

Evaluates:
1. Stage-level and end-to-end pipeline latency (mean, p95, max in ms).
2. NLP IntentRouter classification accuracy across diverse voice commands.
3. Public transit / bus-schedule line extraction precision, recall, and F1.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ai_companion.audio.intent_router import CompanionIntent, IntentRouter
from ai_companion.config import CompanionConfig
from ai_companion.pipeline import AICompanionPipeline
from ai_companion.vision.ocr_engine import extract_bus_and_transit_info

_INTENT_EVAL_CASES: list[tuple[str, CompanionIntent]] = [
    ("read text", CompanionIntent.READ_TEXT),
    ("please scan text on this book", CompanionIntent.READ_TEXT),
    ("read the menu", CompanionIntent.READ_TEXT),
    ("check the bus number", CompanionIntent.READ_BUS),
    ("what is the departure timetable", CompanionIntent.READ_BUS),
    ("detect objects around me", CompanionIntent.DETECT_OBJECTS),
    ("what is in the scene", CompanionIntent.DETECT_OBJECTS),
    ("identify this person", CompanionIntent.IDENTIFY_PERSON),
    ("who is standing nearby", CompanionIntent.IDENTIFY_PERSON),
    ("check obstacle distance", CompanionIntent.CHECK_OBSTACLE),
    ("is the path ahead safe", CompanionIntent.CHECK_OBSTACLE),
    ("describe everything around me", CompanionIntent.FULL_SCAN),
    ("help me with commands", CompanionIntent.HELP),
    ("good morning", CompanionIntent.GREETING),
    ("exit now", CompanionIntent.EXIT),
]

_TRANSIT_EVAL_CASES: list[tuple[str, set[str]]] = [
    (
        "Departures Plat Expt\n"
        "11:45 Exeter St David's Bus On time\n"
        "Non stop bus service\n"
        "11:50 Bristol Parkway Bus On time\n"
        "Coffee shop open",
        {
            "Departures Plat Expt",
            "11:45 Exeter St David's Bus On time",
            "Non stop bus service",
            "11:50 Bristol Parkway Bus On time",
        },
    ),
    (
        "City Bus Terminal\nRoute 500E\n335E\nTicket Counter 2 Open",
        {
            "City Bus Terminal",
            "Route 500E",
            "335E",
        },
    ),
]


@dataclass(slots=True)
class LatencyStats:
    """Summary latency statistics in milliseconds."""

    stage: str
    iterations: int
    mean_ms: float
    p95_ms: float
    max_ms: float


def _measure_latency(stage: str, fn: object, iterations: int) -> LatencyStats:
    samples_ms: list[float] = []
    callable_fn = fn  # type: ignore[assignment]
    for _ in range(iterations):
        t0 = time.perf_counter()
        callable_fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    ordered = sorted(samples_ms)
    p95_idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
    return LatencyStats(
        stage=stage,
        iterations=iterations,
        mean_ms=round(statistics.mean(samples_ms), 3),
        p95_ms=round(ordered[p95_idx], 3),
        max_ms=round(max(samples_ms), 3),
    )


def evaluate_intent_router() -> dict[str, float | int]:
    """Compute intent classification accuracy on the evaluation utterance suite."""
    router = IntentRouter()
    correct = sum(
        1 for text, expected in _INTENT_EVAL_CASES if router.classify(text).intent == expected
    )
    total = len(_INTENT_EVAL_CASES)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4),
    }


def evaluate_transit_parser() -> dict[str, float | int]:
    """Compute precision, recall, and F1 on transit/bus-board extraction fixtures."""
    tp = 0
    fp = 0
    fn = 0
    for text, expected in _TRANSIT_EVAL_CASES:
        predicted = set(extract_bus_and_transit_info(text))
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_benchmark(iterations: int = 100) -> dict[str, object]:
    """Execute pipeline latency and deterministic accuracy benchmarks."""
    with AICompanionPipeline(CompanionConfig(), simulate=True, silent_tts=True) as pipe:
        latency_results = [
            _measure_latency("ocr_read", lambda: pipe.read_text(speak=True), iterations),
            _measure_latency("bus_parser", lambda: pipe.read_bus_info(speak=True), iterations),
            _measure_latency("object_detect", lambda: pipe.detect_objects(speak=True), iterations),
            _measure_latency("face_id", lambda: pipe.identify_person(speak=True), iterations),
            _measure_latency("ultrasonic", lambda: pipe.check_obstacle(speak=True), iterations),
            _measure_latency("full_scan", lambda: pipe.full_scan(speak=True), iterations),
        ]

    return {
        "mode": "simulated",
        "iterations": iterations,
        "latency": [asdict(item) for item in latency_results],
        "intent_router": evaluate_intent_router(),
        "transit_parser": evaluate_transit_parser(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run AI Companion latency and accuracy benchmarks."
    )
    parser.add_argument("--iterations", type=int, default=100, help="Iterations per stage.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = run_benchmark(iterations=args.iterations)
    print("=== AI Companion Benchmark Report (Simulated Backends) ===")
    print(f"Iterations per stage: {report['iterations']}")
    print("\nStage Latency (ms):")
    for row in report["latency"]:  # type: ignore[attr-defined]
        print(
            f"  - {row['stage']:14s} | mean={row['mean_ms']:.3f} ms | "
            f"p95={row['p95_ms']:.3f} ms | max={row['max_ms']:.3f} ms"
        )
    intent_stats = report["intent_router"]  # type: ignore[index]
    transit_stats = report["transit_parser"]  # type: ignore[index]
    print(
        f"\nIntentRouter Accuracy: {intent_stats['correct']}/{intent_stats['total']} "
        f"({intent_stats['accuracy'] * 100:.1f}%)"
    )
    print(
        f"Transit Parser F1:     {transit_stats['f1'] * 100:.1f}% "
        f"(P={transit_stats['precision']:.2f}, R={transit_stats['recall']:.2f})"
    )

    if args.output_json is not None:
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
