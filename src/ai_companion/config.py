"""Configuration schema and loader for the AI Companion system."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CameraConfig:
    """Camera capture settings for webcam, ESP32-CAM, or simulated input."""

    source: str = "0"
    backend: str = "auto"
    frame_width: int = 640
    frame_height: int = 480
    capture_key: str = "z"
    esp32_stream_url: str = "http://192.168.4.1:81/stream"


@dataclass(slots=True)
class OCRConfig:
    """Tesseract OCR preprocessing and extraction settings."""

    language: str = "eng"
    psm: int = 6
    oem: int = 3
    min_confidence: float = 40.0
    tesseract_cmd: str | None = None
    save_captured_frame: bool = False


@dataclass(slots=True)
class ObjectDetectionConfig:
    """Real-time object detection settings (YOLOv8 / MobileNet-SSD)."""

    backend: str = "auto"
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.45
    max_detections: int = 5


@dataclass(slots=True)
class FaceRecognitionConfig:
    """Local facial recognition settings."""

    backend: str = "auto"
    known_faces_dir: str = "data/known_faces"
    tolerance: float = 0.55


@dataclass(slots=True)
class UltrasonicConfig:
    """HC-SR04 / LiDAR proximity sensing thresholds and Raspberry Pi pins."""

    backend: str = "auto"
    trig_pin: int = 23
    echo_pin: int = 24
    warning_distance_cm: float = 150.0
    danger_distance_cm: float = 50.0
    critical_distance_cm: float = 25.0


@dataclass(slots=True)
class AudioConfig:
    """Text-to-Speech and Speech-to-Text voice interface settings."""

    tts_backend: str = "auto"
    speech_rate: int = 125
    language: str = "en"
    stt_backend: str = "auto"
    listen_timeout_sec: float = 5.0


@dataclass(slots=True)
class PrivacyConfig:
    """Privacy-by-design controls for local frame and biometric handling."""

    ephemeral_frames: bool = True
    retention_seconds: int = 0
    allow_cloud_tts: bool = False


@dataclass(slots=True)
class CompanionConfig:
    """Top-level configuration aggregating all subsystem configs."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    object_detection: ObjectDetectionConfig = field(default_factory=ObjectDetectionConfig)
    face_recognition: FaceRecognitionConfig = field(default_factory=FaceRecognitionConfig)
    ultrasonic: UltrasonicConfig = field(default_factory=UltrasonicConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def _merge_dataclass(instance: Any, overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if hasattr(instance, key):
            setattr(instance, key, value)


def load_config(config_path: str | Path | None = None) -> CompanionConfig:
    """Load configuration from JSON file and apply environment overrides."""
    cfg = CompanionConfig()

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        section_map = {
            "camera": cfg.camera,
            "ocr": cfg.ocr,
            "object_detection": cfg.object_detection,
            "face_recognition": cfg.face_recognition,
            "ultrasonic": cfg.ultrasonic,
            "audio": cfg.audio,
            "privacy": cfg.privacy,
        }
        for section, target in section_map.items():
            if section in raw and isinstance(raw[section], dict):
                _merge_dataclass(target, raw[section])

    if tesseract_env := os.environ.get("TESSERACT_CMD"):
        cfg.ocr.tesseract_cmd = tesseract_env
    if camera_env := os.environ.get("AI_COMPANION_CAMERA"):
        cfg.camera.source = camera_env
    if tts_env := os.environ.get("AI_COMPANION_TTS"):
        cfg.audio.tts_backend = tts_env

    return cfg
