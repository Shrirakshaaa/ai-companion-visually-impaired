"""Natural Language Processing (NLP) intent router & conversational empathy module."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class CompanionIntent(str, Enum):
    """Supported user command intents for hands-free navigation and reading."""

    READ_TEXT = "read_text"
    READ_BUS = "read_bus"
    DETECT_OBJECTS = "detect_objects"
    IDENTIFY_PERSON = "identify_person"
    CHECK_OBSTACLE = "check_obstacle"
    FULL_SCAN = "full_scan"
    HELP = "help"
    GREETING = "greeting"
    EXIT = "exit"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class IntentPrediction:
    """Intent classification result with confidence and empathetic reply cue."""

    intent: CompanionIntent
    confidence: float
    matched_keywords: list[str]
    sentiment: str = "neutral"


_INTENT_RULES: list[tuple[CompanionIntent, tuple[str, ...]]] = [
    (CompanionIntent.EXIT, ("exit", "quit", "stop", "shutdown", "goodbye", "bye")),
    (
        CompanionIntent.READ_BUS,
        ("bus", "departure", "transit", "platform", "timetable", "route"),
    ),
    (
        CompanionIntent.READ_TEXT,
        ("read", "text", "ocr", "book", "label", "sign", "menu", "document", "scan text"),
    ),
    (
        CompanionIntent.IDENTIFY_PERSON,
        ("face", "person", "who", "identify", "recognize", "familiar"),
    ),
    (
        CompanionIntent.CHECK_OBSTACLE,
        ("obstacle", "distance", "sensor", "ahead", "safe", "path", "navigate", "collision"),
    ),
    (
        CompanionIntent.DETECT_OBJECTS,
        ("object", "detect", "around", "surroundings", "scene", "what is"),
    ),
    (CompanionIntent.FULL_SCAN, ("describe", "everything", "full scan", "analyze")),
    (CompanionIntent.HELP, ("help", "commands", "what can you do")),
    (CompanionIntent.GREETING, ("hello", "hi", "hey", "good morning", "good evening")),
]

_STRESS_KEYWORDS = ("lost", "worried", "scared", "confused", "stuck", "help me")


class IntentRouter:
    """Lightweight deterministic NLP router suitable for embedded Raspberry Pi execution."""

    def classify(self, utterance: str) -> IntentPrediction:
        """Map natural-language voice commands to structured CompanionIntent actions."""
        cleaned = re.sub(r"[^a-z0-9\s]", " ", utterance.lower()).strip()
        if not cleaned:
            return IntentPrediction(
                intent=CompanionIntent.UNKNOWN,
                confidence=0.0,
                matched_keywords=[],
            )

        sentiment = "distressed" if any(k in cleaned for k in _STRESS_KEYWORDS) else "neutral"

        best_intent = CompanionIntent.UNKNOWN
        best_hits: list[str] = []
        for intent, keywords in _INTENT_RULES:
            hits = [kw for kw in keywords if kw in cleaned]
            if len(hits) > len(best_hits):
                best_hits = hits
                best_intent = intent

        if best_intent == CompanionIntent.UNKNOWN:
            return IntentPrediction(
                intent=CompanionIntent.UNKNOWN,
                confidence=0.2,
                matched_keywords=[],
                sentiment=sentiment,
            )

        confidence = min(0.99, 0.7 + 0.1 * len(best_hits))
        return IntentPrediction(
            intent=best_intent,
            confidence=round(confidence, 2),
            matched_keywords=best_hits,
            sentiment=sentiment,
        )

    @staticmethod
    def build_supportive_prefix(prediction: IntentPrediction) -> str:
        """Provide calm, reassuring conversational prefix if user sounds stressed."""
        if prediction.sentiment == "distressed":
            return "Don't worry, I am here to help. "
        return ""
