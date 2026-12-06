"""Real-time object detection module supporting YOLOv8, MobileNet-SSD, and simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ai_companion.config import ObjectDetectionConfig
from ai_companion.logging_utils import get_logger
from ai_companion.vision.camera import FramePacket

logger = get_logger(__name__)

# Higher-priority classes for blind navigation safety
_PRIORITY_CLASSES: dict[str, int] = {
    "car": 1,
    "bus": 1,
    "truck": 1,
    "motorcycle": 1,
    "bicycle": 1,
    "person": 2,
    "stairs": 2,
    "door": 3,
    "chair": 3,
    "table": 3,
}


@dataclass(slots=True)
class Detection:
    """Single detected object with spatial guidance metadata."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    position_hint: str = "ahead"
    priority: int = 5


def compute_spatial_hint(bbox: tuple[int, int, int, int], frame_width: int) -> str:
    """Map horizontal bounding-box center to directional cue for audio navigation."""
    if frame_width <= 0:
        return "ahead"
    x1, _, x2, _ = bbox
    center_x = (x1 + x2) / 2.0
    ratio = center_x / float(frame_width)
    if ratio < 0.35:
        return "on your left"
    if ratio > 0.65:
        return "on your right"
    return "ahead"


def format_detections_for_speech(detections: list[Detection]) -> str:
    """Format object detections into a concise, natural-sounding spoken summary."""
    if not detections:
        return "No prominent objects detected ahead."
    parts = [f"{det.label} {det.position_hint}" for det in detections]
    return "Detected " + ", ".join(parts) + "."


class ObjectDetectorBackend(ABC):
    """Abstract object detector backend."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        packet: FramePacket,
        config: ObjectDetectionConfig,
    ) -> list[Detection]:
        """Run object detection on a FramePacket."""


class YOLODetectorBackend(ObjectDetectorBackend):
    """Ultralytics YOLOv8 lightweight object detector."""

    name = "yolo"

    def __init__(self, model_path: str = "yolov8n.pt") -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for YOLODetectorBackend. "
                "Install it with: pip install ultralytics"
            ) from exc

        self._model = YOLO(model_path)

    def detect(
        self,
        packet: FramePacket,
        config: ObjectDetectionConfig,
    ) -> list[Detection]:
        if packet.frame is None:
            return []

        results = self._model.predict(
            source=packet.frame,
            conf=config.confidence_threshold,
            verbose=False,
        )
        detections: list[Detection] = []
        for res in results:
            names: dict[int, str] = getattr(res, "names", {})
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                label = names.get(cls_id, str(cls_id))
                detections.append(
                    Detection(
                        label=label,
                        confidence=round(conf, 3),
                        bbox=(x1, y1, x2, y2),
                        position_hint=compute_spatial_hint((x1, y1, x2, y2), packet.width),
                        priority=_PRIORITY_CLASSES.get(label.lower(), 5),
                    )
                )
        return detections


class SimulatedObjectDetectorBackend(ObjectDetectorBackend):
    """Deterministic simulated detector for testing and hardware-free demos."""

    name = "simulated"

    def detect(
        self,
        packet: FramePacket,
        config: ObjectDetectionConfig,
    ) -> list[Detection]:
        raw_items: list[dict[str, Any]] = packet.metadata.get("simulated_objects", [])
        detections: list[Detection] = []
        for item in raw_items:
            conf = float(item.get("confidence", 0.0))
            if conf < config.confidence_threshold:
                continue
            bbox_raw = item.get("bbox", [0, 0, 100, 100])
            bbox = (int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3]))
            label = str(item.get("label", "object"))
            detections.append(
                Detection(
                    label=label,
                    confidence=round(conf, 3),
                    bbox=bbox,
                    position_hint=compute_spatial_hint(bbox, packet.width),
                    priority=_PRIORITY_CLASSES.get(label.lower(), 5),
                )
            )
        return detections


class ObjectDetector:
    """High-level object detector that prioritizes safety-critical detections."""

    def __init__(
        self,
        config: ObjectDetectionConfig | None = None,
        backend: ObjectDetectorBackend | None = None,
    ) -> None:
        self.config = config or ObjectDetectionConfig()
        self.backend = backend or self._resolve_backend(self.config)

    @staticmethod
    def _resolve_backend(config: ObjectDetectionConfig) -> ObjectDetectorBackend:
        if config.backend == "simulated":
            return SimulatedObjectDetectorBackend()
        try:
            return YOLODetectorBackend(model_path=config.model_path)
        except Exception as exc:
            logger.warning("YOLO unavailable (%s); using SimulatedObjectDetectorBackend.", exc)
            return SimulatedObjectDetectorBackend()

    def detect(self, packet: FramePacket) -> list[Detection]:
        """Detect objects, sort by safety priority & confidence, and truncate to max_detections."""
        detections = self.backend.detect(packet, self.config)
        detections.sort(key=lambda d: (d.priority, -d.confidence))
        return detections[: self.config.max_detections]
