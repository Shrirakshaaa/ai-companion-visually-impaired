"""Hardware sensor modules for obstacle avoidance and proximity feedback."""

from ai_companion.sensors.ultrasonic import (
    ObstacleAlert,
    SimulatedUltrasonicBackend,
    UltrasonicGPIOBehavior,
    UltrasonicSensor,
    classify_proximity,
    compute_alert_interval_sec,
    pulse_duration_to_distance_cm,
)

__all__ = [
    "ObstacleAlert",
    "SimulatedUltrasonicBackend",
    "UltrasonicGPIOBehavior",
    "UltrasonicSensor",
    "classify_proximity",
    "compute_alert_interval_sec",
    "pulse_duration_to_distance_cm",
]
