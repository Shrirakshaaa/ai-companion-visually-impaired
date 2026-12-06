"""Unit tests for TTS normalization, privacy guard, and config loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ai_companion.audio.tts_engine import ConsoleTTSBackend, TTSEngine
from ai_companion.config import AudioConfig, PrivacyConfig, load_config
from ai_companion.security.privacy import PrivacyGuard, sanitize_filename


class TestTTSAndPrivacy(unittest.TestCase):
    def test_console_tts_normalizes_text(self) -> None:
        backend = ConsoleTTSBackend(echo=False)
        tts = TTSEngine(AudioConfig(), backend=backend)
        spoken = tts.speak("  Hello\n   world  ")
        self.assertEqual(spoken, "Hello world")
        self.assertEqual(backend.history, ["Hello world"])

    def test_privacy_guard_ephemeral_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "saved_img.jpg"
            tmp_file.write_bytes(b"fake-jpeg")
            guard = PrivacyGuard(PrivacyConfig(ephemeral_frames=True))
            self.assertTrue(guard.cleanup_temp_file(tmp_file))
            self.assertFalse(tmp_file.exists())

    def test_sanitize_filename_and_anonymize(self) -> None:
        self.assertEqual(sanitize_filename("Prof. Bharati!"), "prof_bharati")
        p1 = PrivacyGuard.anonymize_identifier("user-1")
        p2 = PrivacyGuard.anonymize_identifier("user-1")
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 16)

    def test_load_default_config(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "config" / "default_config.json"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.ocr.language, "eng")
        self.assertEqual(cfg.ultrasonic.trig_pin, 23)


if __name__ == "__main__":
    unittest.main()
