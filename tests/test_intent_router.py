"""Unit tests for voice command NLP intent classification and empathetic prefixing."""

from __future__ import annotations

import unittest

from ai_companion.audio.intent_router import CompanionIntent, IntentRouter


class TestIntentRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_core_commands(self) -> None:
        self.assertEqual(self.router.classify("Please read text").intent, CompanionIntent.READ_TEXT)
        self.assertEqual(
            self.router.classify("Check the bus number").intent,
            CompanionIntent.READ_BUS,
        )
        self.assertEqual(
            self.router.classify("Detect objects around me").intent,
            CompanionIntent.DETECT_OBJECTS,
        )
        self.assertEqual(
            self.router.classify("Identify this person").intent,
            CompanionIntent.IDENTIFY_PERSON,
        )
        self.assertEqual(
            self.router.classify("Check obstacle distance").intent,
            CompanionIntent.CHECK_OBSTACLE,
        )
        self.assertEqual(self.router.classify("Exit now").intent, CompanionIntent.EXIT)

    def test_distressed_sentiment_triggers_supportive_prefix(self) -> None:
        pred = self.router.classify("I am confused, please detect objects")
        self.assertEqual(pred.sentiment, "distressed")
        self.assertEqual(pred.intent, CompanionIntent.DETECT_OBJECTS)
        prefix = self.router.build_supportive_prefix(pred)
        self.assertIn("Don't worry", prefix)


if __name__ == "__main__":
    unittest.main()
