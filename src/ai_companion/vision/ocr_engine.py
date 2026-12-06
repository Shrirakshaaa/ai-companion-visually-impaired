"""Optical Character Recognition (OCR) engine using Tesseract with transit/signboard parsing."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ai_companion.config import OCRConfig
from ai_companion.logging_utils import get_logger
from ai_companion.vision.camera import FramePacket
from ai_companion.vision.preprocessing import ImagePreprocessor

logger = get_logger(__name__)

_BUS_LINE_PATTERN = re.compile(
    r"(?:\bbus\b|\broute\b|\bplat(?:form)?\b|\bdepartures?\b|\b\d{1,2}:\d{2}\b|\b\d{2,3}[A-Z]?\b)",
    re.IGNORECASE,
)
_ROUTE_TOKEN_PATTERN = re.compile(r"\b(?:Route\s*)?(\d{1,4}[A-Z]?)\b", re.IGNORECASE)


@dataclass(slots=True)
class OCRResult:
    """Structured OCR output with cleaned text, confidence, and transit cues."""

    raw_text: str
    cleaned_text: str
    lines: list[str] = field(default_factory=list)
    bus_routes: list[str] = field(default_factory=list)
    confidence: float = 0.0
    lighting_warning: str | None = None
    backend: str = "unknown"


def clean_ocr_text(text: str) -> str:
    """Normalize OCR whitespace and strip stray control characters."""
    if not text:
        return ""
    sanitized = text.replace("\x0c", " ").replace("\x0b", " ")
    lines: list[str] = []
    for raw_line in sanitized.splitlines():
        normalized = re.sub(r"[^\x20-\x7E]+", " ", raw_line)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if normalized:
            lines.append(normalized)
    return "\n".join(lines)


def extract_bus_and_transit_info(text: str) -> list[str]:
    """Identify public transit schedules, bus numbers, and departure lines."""
    if not text:
        return []
    matches: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _BUS_LINE_PATTERN.search(stripped):
            matches.append(stripped)
            continue
        if len(stripped) <= 12 and _ROUTE_TOKEN_PATTERN.fullmatch(stripped):
            matches.append(stripped)
    return matches


class OCRBackend(ABC):
    """Abstract OCR backend."""

    name: str = "base"

    @abstractmethod
    def extract(self, image: Any, packet: FramePacket, config: OCRConfig) -> tuple[str, float]:
        """Return (raw_text, mean_confidence)."""


class TesseractOCRBackend(OCRBackend):
    """Tesseract OCR backend via pytesseract."""

    name = "tesseract"

    def __init__(self, tesseract_cmd: str | None = None) -> None:
        try:
            import pytesseract  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "pytesseract is required for TesseractOCRBackend. "
                "Install it with: pip install pytesseract"
            ) from exc

        self._pytesseract = pytesseract
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def extract(self, image: Any, packet: FramePacket, config: OCRConfig) -> tuple[str, float]:
        target = image if image is not None else packet.frame
        if target is None:
            return "", 0.0

        tess_config = f"--oem {config.oem} --psm {config.psm}"
        data = self._pytesseract.image_to_data(
            target,
            lang=config.language,
            config=tess_config,
            output_type=self._pytesseract.Output.DICT,
        )

        words: list[str] = []
        confidences: list[float] = []
        for word, conf_str in zip(data.get("text", []), data.get("conf", []), strict=False):
            try:
                conf = float(conf_str)
            except (TypeError, ValueError):
                conf = -1.0
            token = word.strip()
            if token and conf >= config.min_confidence:
                words.append(token)
                confidences.append(conf)

        raw_text = self._pytesseract.image_to_string(
            target,
            lang=config.language,
            config=tess_config,
        )
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return raw_text, round(mean_conf, 2)


class SimulatedOCRBackend(OCRBackend):
    """Deterministic OCR backend using simulated scene metadata for tests/demos."""

    name = "simulated"

    def extract(self, image: Any, packet: FramePacket, config: OCRConfig) -> tuple[str, float]:
        text = str(packet.metadata.get("simulated_text", ""))
        return text, 94.5 if text else 0.0


class OCREngine:
    """End-to-end OCR pipeline combining preprocessing, text extraction, and transit parsing."""

    def __init__(
        self,
        config: OCRConfig | None = None,
        backend: OCRBackend | None = None,
        preprocessor: ImagePreprocessor | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.backend = backend or self._resolve_backend(self.config)

    @staticmethod
    def _resolve_backend(config: OCRConfig) -> OCRBackend:
        try:
            return TesseractOCRBackend(tesseract_cmd=config.tesseract_cmd)
        except Exception as exc:
            logger.warning("Tesseract unavailable (%s); using SimulatedOCRBackend.", exc)
            return SimulatedOCRBackend()

    def read(self, packet: FramePacket) -> OCRResult:
        """Preprocess a FramePacket and extract readable text + bus route cues."""
        sim_brightness = packet.metadata.get("mean_brightness")
        prep = self.preprocessor.process(packet.frame, simulated_brightness=sim_brightness)

        raw_text, confidence = self.backend.extract(prep.image, packet, self.config)
        cleaned = clean_ocr_text(raw_text)
        lines = [ln for ln in cleaned.splitlines() if ln]
        bus_routes = extract_bus_and_transit_info(cleaned)

        lighting_warning: str | None = None
        if prep.lighting_condition == "low_light":
            lighting_warning = "Low lighting detected; OCR accuracy may be reduced."
        elif prep.lighting_condition == "overexposed":
            lighting_warning = "Bright glare detected; adjust camera angle for clearer text."

        return OCRResult(
            raw_text=raw_text,
            cleaned_text=cleaned,
            lines=lines,
            bus_routes=bus_routes,
            confidence=confidence,
            lighting_warning=lighting_warning,
            backend=self.backend.name,
        )
