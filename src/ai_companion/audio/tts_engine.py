"""Text-to-Speech synthesis supporting offline pyttsx3, gTTS, and console output."""

from __future__ import annotations

import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from ai_companion.config import AudioConfig
from ai_companion.logging_utils import get_logger

logger = get_logger(__name__)


class TTSBackend(ABC):
    """Abstract Text-to-Speech backend."""

    name: str = "base"

    @abstractmethod
    def speak(self, text: str, config: AudioConfig) -> None:
        """Deliver spoken audio for the given text."""


class Pyttsx3TTSBackend(TTSBackend):
    """Offline TTS via pyttsx3 (Windows SAPI5 / Linux espeak / macOS NSSpeechSynthesizer)."""

    name = "pyttsx3"

    def __init__(self, rate: int = 125) -> None:
        try:
            import pyttsx3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("pyttsx3 is required for Pyttsx3TTSBackend.") from exc

        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", rate)

    def speak(self, text: str, config: AudioConfig) -> None:
        self._engine.setProperty("rate", config.speech_rate)
        self._engine.say(text)
        self._engine.runAndWait()


class GTTSBackend(TTSBackend):
    """Online Google Text-to-Speech backend (explicitly opt-in via privacy.allow_cloud_tts)."""

    name = "gtts"

    def __init__(self) -> None:
        try:
            from gtts import gTTS  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("gTTS is required for GTTSBackend.") from exc
        self._gtts_cls = gTTS

    def speak(self, text: str, config: AudioConfig) -> None:
        tts = self._gtts_cls(text=text, lang=config.language)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            tts.save(str(tmp_path))
            try:
                from playsound import playsound  # type: ignore[import-not-found]

                playsound(str(tmp_path))
            except ImportError:
                logger.info("Saved gTTS audio clip to %s (playsound not installed).", tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


class ConsoleTTSBackend(TTSBackend):
    """Headless/testing TTS backend that records spoken utterances in memory."""

    name = "console"

    def __init__(self, echo: bool = True) -> None:
        self.echo = echo
        self.history: list[str] = []

    def speak(self, text: str, config: AudioConfig) -> None:
        self.history.append(text)
        if self.echo:
            print(f"[TTS] {text}")


class TTSEngine:
    """High-level speech synthesizer with automatic offline fallback."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        backend: TTSBackend | None = None,
        allow_cloud_tts: bool = False,
    ) -> None:
        self.config = config or AudioConfig()
        self.backend = backend or self._resolve_backend(self.config, allow_cloud_tts)

    @staticmethod
    def _resolve_backend(config: AudioConfig, allow_cloud_tts: bool) -> TTSBackend:
        requested = config.tts_backend.lower()
        if requested == "console":
            return ConsoleTTSBackend()
        if requested == "gtts":
            if not allow_cloud_tts:
                logger.warning("Cloud TTS disabled by privacy config; falling back.")
            else:
                try:
                    return GTTSBackend()
                except Exception as exc:
                    logger.warning("gTTS unavailable (%s); falling back.", exc)
        if requested in {"auto", "pyttsx3"}:
            try:
                return Pyttsx3TTSBackend(rate=config.speech_rate)
            except Exception as exc:
                logger.warning("pyttsx3 unavailable (%s); using ConsoleTTSBackend.", exc)
        return ConsoleTTSBackend()

    def speak(self, text: str) -> str:
        """Speak normalized text and return the spoken string."""
        cleaned = " ".join(text.split())
        if not cleaned:
            return ""
        self.backend.speak(cleaned, self.config)
        return cleaned
