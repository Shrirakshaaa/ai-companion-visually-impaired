"""Camera capture abstractions supporting Webcam, ESP32-CAM, static images, and simulation."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_companion.config import CameraConfig
from ai_companion.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class FramePacket:
    """Container for a single captured frame and associated metadata."""

    frame: Any
    width: int
    height: int
    source: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class CameraSource(ABC):
    """Abstract base class for camera input providers."""

    @abstractmethod
    def capture(self) -> FramePacket:
        """Capture and return a single FramePacket."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying camera resources."""

    def __enter__(self) -> CameraSource:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class OpenCVCamera(CameraSource):
    """OpenCV VideoCapture wrapper for USB webcams or ESP32-CAM MJPEG streams."""

    def __init__(self, source: int | str = 0, width: int = 640, height: int = 480) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "opencv-python is required for OpenCVCamera. "
                "Install it with: pip install opencv-python"
            ) from exc

        self._cv2 = cv2
        self._source = source
        parsed_source: int | str = (
            int(source) if isinstance(source, str) and source.isdigit() else source
        )
        self._cap = cv2.VideoCapture(parsed_source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Unable to open camera source: {source}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def capture(self) -> FramePacket:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame from camera source: {self._source}")
        h, w = frame.shape[:2]
        return FramePacket(
            frame=frame,
            width=int(w),
            height=int(h),
            source=f"opencv:{self._source}",
        )

    def close(self) -> None:
        if hasattr(self, "_cap") and self._cap is not None:
            self._cap.release()


class ImageFileCamera(CameraSource):
    """Loads an image file from disk for offline OCR/detection inference."""

    def __init__(self, image_path: str | Path) -> None:
        self.path = Path(image_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Image file not found: {self.path}")

    def capture(self) -> FramePacket:
        try:
            import cv2  # type: ignore[import-not-found]

            image = cv2.imread(str(self.path))
            if image is None:
                raise RuntimeError(f"OpenCV could not decode image: {self.path}")
            h, w = image.shape[:2]
            return FramePacket(
                frame=image,
                width=int(w),
                height=int(h),
                source=f"file:{self.path}",
            )
        except ImportError:
            try:
                from PIL import Image  # type: ignore[import-not-found]

                with Image.open(self.path) as img:
                    w, h = img.size
                    return FramePacket(
                        frame=img.copy(),
                        width=int(w),
                        height=int(h),
                        source=f"file:{self.path}",
                    )
            except ImportError:
                raw_bytes = self.path.read_bytes()
                return FramePacket(
                    frame=raw_bytes,
                    width=640,
                    height=480,
                    source=f"file:{self.path}",
                )

    def close(self) -> None:
        return None


class SimulatedCamera(CameraSource):
    """Deterministic simulated camera for testing, CI, and hardware-free demos."""

    DEFAULT_SCENES: list[dict[str, Any]] = [
        {
            "scene_name": "bus_departure_board",
            "simulated_text": (
                "Departures Plat Expt\n"
                "11:45 Exeter St David's Bus On time\n"
                "Non stop bus service\n"
                "11:50 Bristol Parkway Bus On time\n"
                "12:30 Newton Abbot 4 On time"
            ),
            "simulated_objects": [
                {"label": "bus", "confidence": 0.91, "bbox": [180, 120, 480, 380]},
                {"label": "person", "confidence": 0.87, "bbox": [40, 150, 150, 430]},
            ],
            "simulated_faces": [
                {"name": "Bharati", "confidence": 0.89, "bbox": [60, 160, 130, 240]}
            ],
            "mean_brightness": 135.0,
        },
        {
            "scene_name": "product_book_label",
            "simulated_text": (
                "Compact Oxford English Dictionary\n"
                "Find words quickly with easy-to-use colour layout\n"
                "1-year limited warranty"
            ),
            "simulated_objects": [
                {"label": "book", "confidence": 0.94, "bbox": [200, 100, 460, 390]},
            ],
            "simulated_faces": [],
            "mean_brightness": 148.0,
        },
        {
            "scene_name": "indoor_corridor",
            "simulated_text": "EXIT -> Stairs Ahead",
            "simulated_objects": [
                {"label": "door", "confidence": 0.88, "bbox": [240, 80, 410, 420]},
                {"label": "chair", "confidence": 0.82, "bbox": [490, 250, 610, 450]},
            ],
            "simulated_faces": [
                {"name": "Unknown", "confidence": 0.62, "bbox": [290, 110, 360, 200]}
            ],
            "mean_brightness": 72.0,
        },
    ]

    def __init__(self, scenes: list[dict[str, Any]] | None = None) -> None:
        self._scenes = scenes or self.DEFAULT_SCENES
        self._index = 0

    def capture(self) -> FramePacket:
        scene = self._scenes[self._index % len(self._scenes)]
        self._index += 1
        return FramePacket(
            frame=None,
            width=640,
            height=480,
            source=f"simulated:{scene.get('scene_name', 'scene')}",
            metadata=dict(scene),
        )

    def close(self) -> None:
        return None


def create_camera(
    config: CameraConfig,
    image_path: str | Path | None = None,
    simulate: bool = False,
) -> CameraSource:
    """Factory that selects the appropriate camera backend."""
    if image_path is not None:
        return ImageFileCamera(image_path)

    if simulate or config.backend == "simulated":
        return SimulatedCamera()

    source: str | int = (
        config.esp32_stream_url if config.backend == "esp32" else config.source
    )

    try:
        return OpenCVCamera(source=source, width=config.frame_width, height=config.frame_height)
    except Exception as exc:
        if config.backend == "auto":
            logger.warning("Falling back to SimulatedCamera (%s)", exc)
            return SimulatedCamera()
        raise
