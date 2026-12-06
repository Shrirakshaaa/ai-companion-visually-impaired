"""Local facial recognition module for identifying familiar individuals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_companion.config import FaceRecognitionConfig
from ai_companion.logging_utils import get_logger
from ai_companion.vision.camera import FramePacket

logger = get_logger(__name__)


@dataclass(slots=True)
class FaceMatch:
    """Represents a detected face and whether it matched an enrolled profile."""

    name: str
    confidence: float
    is_known: bool
    bbox: tuple[int, int, int, int] | None = None


def format_face_matches_for_speech(matches: list[FaceMatch]) -> str:
    """Convert face recognition results into concise spoken feedback."""
    if not matches:
        return "No faces detected in view."
    known = [m.name for m in matches if m.is_known]
    unknown_count = sum(1 for m in matches if not m.is_known)

    segments: list[str] = []
    if known:
        segments.append("Recognized " + ", ".join(known))
    if unknown_count == 1:
        segments.append("1 unfamiliar person nearby")
    elif unknown_count > 1:
        segments.append(f"{unknown_count} unfamiliar people nearby")
    return ". ".join(segments) + "."


class FaceRecognitionBackend(ABC):
    """Abstract backend for facial recognition."""

    name: str = "base"

    @abstractmethod
    def recognize(self, packet: FramePacket, config: FaceRecognitionConfig) -> list[FaceMatch]:
        """Detect and match faces in the given FramePacket."""


class LocalFaceRecognitionBackend(FaceRecognitionBackend):
    """Offline facial recognition powered by the `face_recognition` (dlib) library."""

    name = "face_recognition"

    def __init__(self, known_faces_dir: str | Path) -> None:
        try:
            import face_recognition  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "face_recognition is required for LocalFaceRecognitionBackend."
            ) from exc

        self._fr = face_recognition
        self._encodings: list[Any] = []
        self._names: list[str] = []
        self._load_known_faces(Path(known_faces_dir))

    def _load_known_faces(self, directory: Path) -> None:
        if not directory.exists():
            return
        for img_path in sorted(directory.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image = self._fr.load_image_file(str(img_path))
            encs = self._fr.face_encodings(image)
            if encs:
                self._encodings.append(encs[0])
                self._names.append(img_path.stem.replace("_", " ").title())

    def recognize(self, packet: FramePacket, config: FaceRecognitionConfig) -> list[FaceMatch]:
        if packet.frame is None:
            return []

        rgb = packet.frame[:, :, ::-1]
        locations = self._fr.face_locations(rgb)
        encodings = self._fr.face_encodings(rgb, locations)

        matches: list[FaceMatch] = []
        for (top, right, bottom, left), enc in zip(locations, encodings, strict=False):
            name = "Unknown"
            is_known = False
            confidence = 0.0

            if self._encodings:
                distances = self._fr.face_distance(self._encodings, enc)
                best_idx = int(distances.argmin())
                best_dist = float(distances[best_idx])
                if best_dist <= config.tolerance:
                    name = self._names[best_idx]
                    is_known = True
                    confidence = round(max(0.0, 1.0 - best_dist), 3)

            matches.append(
                FaceMatch(
                    name=name,
                    confidence=confidence,
                    is_known=is_known,
                    bbox=(left, top, right, bottom),
                )
            )
        return matches


class SimulatedFaceBackend(FaceRecognitionBackend):
    """Simulated face recognizer for hardware-free testing and demos."""

    name = "simulated"

    def recognize(self, packet: FramePacket, config: FaceRecognitionConfig) -> list[FaceMatch]:
        items: list[dict[str, Any]] = packet.metadata.get("simulated_faces", [])
        matches: list[FaceMatch] = []
        for item in items:
            name = str(item.get("name", "Unknown"))
            is_known = name.lower() != "unknown"
            bbox_raw = item.get("bbox")
            bbox = (
                (int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3]))
                if bbox_raw
                else None
            )
            matches.append(
                FaceMatch(
                    name=name,
                    confidence=float(item.get("confidence", 0.0)),
                    is_known=is_known,
                    bbox=bbox,
                )
            )
        return matches


class FaceRecognizer:
    """High-level face recognizer with automatic simulation fallback."""

    def __init__(
        self,
        config: FaceRecognitionConfig | None = None,
        backend: FaceRecognitionBackend | None = None,
    ) -> None:
        self.config = config or FaceRecognitionConfig()
        self.backend = backend or self._resolve_backend(self.config)

    @staticmethod
    def _resolve_backend(config: FaceRecognitionConfig) -> FaceRecognitionBackend:
        if config.backend == "simulated":
            return SimulatedFaceBackend()
        try:
            return LocalFaceRecognitionBackend(known_faces_dir=config.known_faces_dir)
        except Exception as exc:
            logger.warning("face_recognition unavailable (%s); using SimulatedFaceBackend.", exc)
            return SimulatedFaceBackend()

    def recognize(self, packet: FramePacket) -> list[FaceMatch]:
        """Identify known individuals in the captured frame."""
        return self.backend.recognize(packet, self.config)
