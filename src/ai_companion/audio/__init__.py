"""Audio interaction modules: Text-to-Speech, Speech-to-Text, and NLP intent routing."""

from ai_companion.audio.intent_router import CompanionIntent, IntentPrediction, IntentRouter
from ai_companion.audio.speech_input import SpeechInput, SimulatedSpeechBackend
from ai_companion.audio.tts_engine import ConsoleTTSBackend, TTSEngine

__all__ = [
    "CompanionIntent",
    "ConsoleTTSBackend",
    "IntentPrediction",
    "IntentRouter",
    "SimulatedSpeechBackend",
    "SpeechInput",
    "TTSEngine",
]
