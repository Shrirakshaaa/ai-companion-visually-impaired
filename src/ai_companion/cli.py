"""Command-line interface for the AI Companion for Visually Impaired system."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_companion.audio.speech_input import SimulatedSpeechBackend, SpeechInput
from ai_companion.config import load_config
from ai_companion.pipeline import AICompanionPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ai-companion",
        description=(
            "AI Companion for Visually Impaired: OCR, Object Detection, "
            "Face ID, Ultrasonic & Voice."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to JSON configuration file (defaults to built-in config).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run with simulated camera, sensors, and speech backends (no hardware required).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional static image path for offline OCR/object/face inference.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output in addition to TTS speech.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("ocr", help="Capture image and read printed/handwritten text aloud.")
    subparsers.add_parser("bus", help="Extract and announce bus numbers and departure times.")
    subparsers.add_parser("detect", help="Detect surrounding objects with spatial direction hints.")
    subparsers.add_parser("face", help="Identify familiar faces from local known_faces store.")
    subparsers.add_parser(
        "obstacle",
        help="Check ultrasonic/LiDAR distance and emit safety warning.",
    )
    subparsers.add_parser(
        "scan",
        help="Run fused multimodal scan (obstacle + objects + faces + OCR).",
    )
    subparsers.add_parser("demo", help="Run a complete simulated multimodal walkthrough.")

    voice_parser = subparsers.add_parser("voice", help="Run interactive voice command loop.")
    voice_parser.add_argument(
        "--turns",
        type=int,
        default=5,
        help="Maximum number of voice turns before exiting.",
    )

    key_parser = subparsers.add_parser(
        "webcam-key",
        help=(
            "Run live OpenCV preview loop triggered by key press "
            "(press 'z' to read, 'q' to quit)."
        ),
    )
    key_parser.add_argument(
        "--key",
        default="z",
        help="Trigger character for OCR capture (default: z).",
    )

    return parser


def _run_webcam_key_loop(pipeline: AICompanionPipeline, trigger_key: str) -> int:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        print(
            "Error: opencv-python is required for webcam-key mode. "
            "Use --simulate or install opencv-python.",
            file=sys.stderr,
        )
        return 1

    print(f"Live preview started. Press '{trigger_key}' to capture & read text, 'q' to quit.")
    while True:
        packet = pipeline.camera.capture()
        if packet.frame is not None:
            cv2.imshow("AI Companion - Press 'z' for OCR, 'q' to quit", packet.frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(trigger_key):
            ocr_res = pipeline.ocr.read(packet)
            spoken = ocr_res.cleaned_text or "No text detected."
            print(f"[OCR] {spoken}")
            pipeline.tts.speak(spoken)
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "demo":
        args.simulate = True

    speech = (
        SpeechInput(cfg.audio, backend=SimulatedSpeechBackend())
        if args.simulate
        else None
    )

    with AICompanionPipeline(
        cfg,
        simulate=args.simulate,
        image_path=args.image,
        speech_input=speech,
    ) as pipeline:
        if args.command == "ocr":
            resp = pipeline.read_text()
        elif args.command == "bus":
            resp = pipeline.read_bus_info()
        elif args.command == "detect":
            resp = pipeline.detect_objects()
        elif args.command == "face":
            resp = pipeline.identify_person()
        elif args.command == "obstacle":
            resp = pipeline.check_obstacle()
        elif args.command == "scan":
            resp = pipeline.full_scan()
        elif args.command == "voice":
            responses = pipeline.run_voice_loop(max_turns=args.turns)
            if args.json:
                print(
                    json.dumps(
                        [
                            {
                                "intent": r.intent.value,
                                "spoken_text": r.spoken_text,
                                "latency_ms": r.latency_ms,
                            }
                            for r in responses
                        ],
                        indent=2,
                    )
                )
            return 0
        elif args.command == "demo":
            print("=== AI Companion Multimodal Simulation Demo ===")
            demo_cmds = (
                "bus number",
                "read text",
                "detect object",
                "identify person",
                "check obstacle",
            )
            for cmd in demo_cmds:
                print(f"\n> Voice Command: {cmd!r}")
                r = pipeline.handle_command(cmd)
                print(f"  Intent: {r.intent.value} | Latency: {r.latency_ms} ms")
            return 0
        elif args.command == "webcam-key":
            return _run_webcam_key_loop(pipeline, args.key)
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2

        if args.json:
            payload = {
                "intent": resp.intent.value,
                "spoken_text": resp.spoken_text,
                "latency_ms": resp.latency_ms,
                "bus_routes": resp.ocr_result.bus_routes if resp.ocr_result else [],
                "detections": [
                    {
                        "label": d.label,
                        "confidence": d.confidence,
                        "position": d.position_hint,
                    }
                    for d in resp.detections
                ],
                "faces": [
                    {"name": f.name, "is_known": f.is_known, "confidence": f.confidence}
                    for f in resp.face_matches
                ],
                "obstacle": (
                    {
                        "distance_cm": resp.obstacle_alert.distance_cm,
                        "severity": resp.obstacle_alert.severity,
                    }
                    if resp.obstacle_alert
                    else None
                ),
            }
            print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
