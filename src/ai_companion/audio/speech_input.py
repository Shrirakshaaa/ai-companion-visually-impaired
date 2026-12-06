"""Speech-to-Text input provider with microphone and simulated/CLI fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ai_companion.config import AudioConfig
from ai_companion.logging_utils import get_logger

logger = get_logger(__name__)


class SpeechBackend(ABC):
    """Abstract Speech-to-Text provider."""

    name: str = "base"

    @abstractmethod
    def listen(self, timeout_sec: float) -> str:
        """Capture and transcribe a spoken user command."""


class MicrophoneSpeechBackend(SpeechBackend):
    """Microphone voice recognition powered by `SpeechRecognition`."""

    name = "microphone"

    def __init__(self) -> None:
        try:
            import speech_recognition as sr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SpeechRecognition is required for MicrophoneSpeechBackend."
            ) from exc
        self._sr = sr
        self._recognizer = sr.Recognizer()

    def listen(self, timeout_sec: float) -> str:
        sr = self._sr
        with sr.Microphone() as source:
            self._recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = self._recognizer.listen(source, timeout=timeout_sec)
        try:
            return str(self._recognizer.recognize_google(audio))
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as exc:
            logger.warning("Speech recognition service unavailable: %s", exc)
            return ""


class SimulatedSpeechBackend(SpeechBackend):
    """Deterministic sequence of voice commands for testing and headless demos."""

    name = "simulated"

    def __init__(self, commands: list[str] | None = None) -> None:
        self._commands = commands or [
            "read text",
            "detect object",
            "identify person",
            "check obstacle",
            "exit",
        ]
        self._idx = 0

    def listen(self, timeout_sec: float) -> str:
        if self._idx >= len(self._commands):
            return "exit"
        cmd = self._commands[self._idx]
        self._idx += 1
        return cmd


class SpeechInput:
    """High-level voice input handler with graceful fallback."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        backend: SpeechBackend | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        self.backend = backend or self._resolve_backend(self.config)

    @staticmethod
    def _resolve_backend(config: AudioConfig) -> SpeechBackend:
        if config.stt_backend == "simulated":
            return SimulatedSpeechBackend()
        try:
            return MicrophoneSpeechBackend()
        except Exception as exc:
            logger.warning("Microphone STT unavailable (%s); using SimulatedSpeechBackend.", exc)
            return SimulatedSpeechBackend()

    def listen(self) -> str:
        """Listen for a single command and normalize whitespace."""
        return self.backend.listen(self.config.listen_timeout_sec).strip()
