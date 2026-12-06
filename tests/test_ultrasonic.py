"""Unit tests for ultrasonic pulse physics, alert tiers, and progressive intervals."""

from __future__ import annotations

import unittest

from ai_companion.config import UltrasonicConfig
from ai_companion.sensors.ultrasonic import (
    SimulatedUltrasonicBackend,
    UltrasonicSensor,
    classify_proximity,
    compute_alert_interval_sec,
    pulse_duration_to_distance_cm,
)


class TestUltrasonicSensor(unittest.TestCase):
    def test_pulse_duration_to_distance_cm(self) -> None:
        # 0.002s * 17150 cm/s = 34.3 cm
        self.assertAlmostEqual(pulse_duration_to_distance_cm(0.002), 34.3, places=2)
        with self.assertRaises(ValueError):
            pulse_duration_to_distance_cm(-0.001)

    def test_progressive_alert_interval_decreases_as_obstacle_approaches(self) -> None:
        cfg = UltrasonicConfig()
        self.assertIsNone(compute_alert_interval_sec(200.0, cfg))
        far_interval = compute_alert_interval_sec(130.0, cfg)
        near_interval = compute_alert_interval_sec(40.0, cfg)
        critical_interval = compute_alert_interval_sec(15.0, cfg)
        assert (
            far_interval is not None
            and near_interval is not None
            and critical_interval is not None
        )
        self.assertGreater(far_interval, near_interval)
        self.assertGreater(near_interval, critical_interval)
        self.assertEqual(critical_interval, 0.2)

    def test_sensor_alert_tiers(self) -> None:
        cfg = UltrasonicConfig()
        self.assertEqual(classify_proximity(180.0, cfg), "clear")
        self.assertEqual(classify_proximity(90.0, cfg), "caution")
        self.assertEqual(classify_proximity(35.0, cfg), "danger")
        self.assertEqual(classify_proximity(15.0, cfg), "critical")

        sensor = UltrasonicSensor(cfg, backend=SimulatedUltrasonicBackend([18.0]))
        alert = sensor.check_obstacle()
        self.assertEqual(alert.severity, "critical")
        self.assertIn("Stop!", alert.message)


if __name__ == "__main__":
    unittest.main()
