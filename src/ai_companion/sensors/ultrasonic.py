"""HC-SR04 Ultrasonic / LiDAR distance sensing and progressive proximity alerting."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ai_companion.config import UltrasonicConfig
from ai_companion.logging_utils import get_logger

logger = get_logger(__name__)

# Speed of sound at ~20C in cm/s is ~34300; round-trip factor is 17150 cm/s.
_HALF_SPEED_OF_SOUND_CM_PER_SEC = 17150.0


@dataclass(slots=True)
class ObstacleAlert:
    """Evaluated obstacle proximity status and spoken/audio cue metadata."""

    distance_cm: float
    severity: str  # "clear" | "caution" | "danger" | "critical"
    alert_interval_sec: float | None
    message: str


def pulse_duration_to_distance_cm(pulse_duration_sec: float) -> float:
    """Convert HC-SR04 echo pulse duration (seconds) into distance (centimeters)."""
    if pulse_duration_sec < 0:
        raise ValueError("Pulse duration cannot be negative.")
    return round(pulse_duration_sec * _HALF_SPEED_OF_SOUND_CM_PER_SEC, 2)


def classify_proximity(distance_cm: float, config: UltrasonicConfig) -> str:
    """Classify obstacle distance into safety severity tiers."""
    if distance_cm <= config.critical_distance_cm:
        return "critical"
    if distance_cm <= config.danger_distance_cm:
        return "danger"
    if distance_cm <= config.warning_distance_cm:
        return "caution"
    return "clear"


def compute_alert_interval_sec(distance_cm: float, config: UltrasonicConfig) -> float | None:
    """Compute progressive alert interval (shorter interval = faster beeps as obstacle nears).

    Returns None when the path is clear beyond `warning_distance_cm`.
    """
    if distance_cm > config.warning_distance_cm:
        return None
    if distance_cm <= config.critical_distance_cm:
        return 0.2
    span = max(1.0, config.warning_distance_cm - config.critical_distance_cm)
    normalized = (distance_cm - config.critical_distance_cm) / span
    return round(0.2 + normalized * 1.3, 3)


class DistanceBackend(ABC):
    """Abstract distance-sensor hardware backend."""

    name: str = "base"

    @abstractmethod
    def read_distance_cm(self) -> float:
        """Measure and return distance to nearest obstacle in centimeters."""

    @abstractmethod
    def close(self) -> None:
        """Clean up GPIO resources."""


class UltrasonicGPIOBehavior(DistanceBackend):
    """Raspberry Pi RPi.GPIO driver for the HC-SR04 ultrasonic sensor."""

    name = "rpi_gpio"

    def __init__(self, trig_pin: int = 23, echo_pin: int = 24) -> None:
        try:
            import RPi.GPIO as GPIO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "RPi.GPIO is required for Raspberry Pi ultrasonic sensing."
            ) from exc

        self._gpio = GPIO
        self._trig = trig_pin
        self._echo = echo_pin
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(self._trig, GPIO.OUT)
        GPIO.setup(self._echo, GPIO.IN)
        GPIO.output(self._trig, False)
        time.sleep(0.05)

    def read_distance_cm(self) -> float:
        GPIO = self._gpio
        GPIO.output(self._trig, True)
        time.sleep(0.00001)
        GPIO.output(self._trig, False)

        timeout_at = time.monotonic() + 0.04
        pulse_start = time.monotonic()
        while GPIO.input(self._echo) == 0:
            pulse_start = time.monotonic()
            if pulse_start > timeout_at:
                return 400.0

        pulse_end = time.monotonic()
        timeout_at = pulse_end + 0.04
        while GPIO.input(self._echo) == 1:
            pulse_end = time.monotonic()
            if pulse_end > timeout_at:
                return 400.0

        return pulse_duration_to_distance_cm(pulse_end - pulse_start)

    def close(self) -> None:
        self._gpio.cleanup([self._trig, self._echo])


class SimulatedUltrasonicBackend(DistanceBackend):
    """Deterministic distance sequence for offline testing and simulations."""

    name = "simulated"

    def __init__(self, readings_cm: list[float] | None = None) -> None:
        self._readings = readings_cm or [180.0, 95.0, 42.0, 18.0]
        self._idx = 0

    def read_distance_cm(self) -> float:
        value = float(self._readings[self._idx % len(self._readings)])
        self._idx += 1
        return value

    def close(self) -> None:
        return None


class UltrasonicSensor:
    """High-level proximity monitor producing structured ObstacleAlert evaluations."""

    def __init__(
        self,
        config: UltrasonicConfig | None = None,
        backend: DistanceBackend | None = None,
    ) -> None:
        self.config = config or UltrasonicConfig()
        self.backend = backend or self._resolve_backend(self.config)

    @staticmethod
    def _resolve_backend(config: UltrasonicConfig) -> DistanceBackend:
        if config.backend == "simulated":
            return SimulatedUltrasonicBackend()
        try:
            return UltrasonicGPIOBehavior(trig_pin=config.trig_pin, echo_pin=config.echo_pin)
        except Exception as exc:
            logger.warning("RPi.GPIO unavailable (%s); using SimulatedUltrasonicBackend.", exc)
            return SimulatedUltrasonicBackend()

    def check_obstacle(self) -> ObstacleAlert:
        """Read distance and produce a spoken guidance alert if within range."""
        dist = round(self.backend.read_distance_cm(), 1)
        severity = classify_proximity(dist, self.config)
        interval = compute_alert_interval_sec(dist, self.config)

        if severity == "critical":
            msg = f"Stop! Obstacle very close at {dist:.0f} centimeters."
        elif severity == "danger":
            msg = f"Caution, obstacle ahead at {dist:.0f} centimeters."
        elif severity == "caution":
            msg = f"Object detected {dist:.0f} centimeters ahead."
        else:
            msg = f"Path clear. Nearest obstacle is {dist:.0f} centimeters away."

        return ObstacleAlert(
            distance_cm=dist,
            severity=severity,
            alert_interval_sec=interval,
            message=msg,
        )

    def close(self) -> None:
        self.backend.close()
