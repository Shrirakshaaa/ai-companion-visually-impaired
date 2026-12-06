"""Standalone end-to-end demo script showcasing all AI Companion capabilities."""

from __future__ import annotations

from ai_companion import AICompanionPipeline, CompanionConfig


def main() -> None:
    cfg = CompanionConfig()
    with AICompanionPipeline(cfg, simulate=True) as companion:
        print("--- 1. Transit / Bus Departure OCR ---")
        bus_resp = companion.read_bus_info()
        print(f"Bus routes parsed: {bus_resp.ocr_result.bus_routes if bus_resp.ocr_result else []}")

        print("\n--- 2. Book / Document OCR ---")
        ocr_resp = companion.read_text()
        print(f"Confidence: {ocr_resp.ocr_result.confidence if ocr_resp.ocr_result else 0}%")

        print("\n--- 3. Full Multimodal Environment Scan ---")
        scan_resp = companion.full_scan()
        print(f"Total scan latency: {scan_resp.latency_ms} ms")


if __name__ == "__main__":
    main()
