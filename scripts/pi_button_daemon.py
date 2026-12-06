"""Raspberry Pi physical push-button trigger daemon for hands-free OCR & scanning.

Wiring:
- Momentary push button connected between GPIO 17 (BCM) and GND (uses internal pull-up).
- Short press: Capture image and read text aloud (OCR + TTS).
- Ultrasonic sensor HC-SR04 continuously monitored on GPIO 23 (TRIG) / GPIO 24 (ECHO).
"""

from __future__ import annotations

import signal
import sys
import time

from ai_companion import AICompanionPipeline, load_config
from ai_companion.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> int:
    try:
        from gpiozero import Button  # type: ignore[import-not-found]
    except ImportError:
        logger.error("gpiozero is required on Raspberry Pi. Install via requirements-pi.txt.")
        return 1

    cfg = load_config("config/default_config.json")
    running = True

    def _stop_handler(signum: int, frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    button = Button(17, pull_up=True, bounce_time=0.2)

    with AICompanionPipeline(cfg, simulate=False) as companion:
        button.when_pressed = lambda: companion.read_text(speak=True)
        logger.info("Raspberry Pi AI Companion daemon active. Press GPIO 17 button to read text.")
        companion.tts.speak("AI Companion ready.")

        while running:
            alert = companion.ultrasonic.check_obstacle()
            if alert.severity in {"danger", "critical"}:
                companion.tts.speak(alert.message)
                time.sleep(alert.alert_interval_sec or 0.5)
            else:
                time.sleep(0.5)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
