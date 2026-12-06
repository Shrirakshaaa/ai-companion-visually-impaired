"""End-to-end integration tests for AICompanionPipeline and CLI."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from ai_companion.audio.intent_router import CompanionIntent
from ai_companion.cli import main as cli_main
from ai_companion.config import CompanionConfig
from ai_companion.pipeline import AICompanionPipeline


class TestPipelineE2E(unittest.TestCase):
    def test_simulated_multimodal_commands(self) -> None:
        with AICompanionPipeline(CompanionConfig(), simulate=True, silent_tts=True) as pipe:
            bus_resp = pipe.handle_command("bus number")
            self.assertEqual(bus_resp.intent, CompanionIntent.READ_BUS)
            self.assertIn("11:45 Exeter St David's Bus On time", bus_resp.spoken_text)

            ocr_resp = pipe.handle_command("read text")
            self.assertEqual(ocr_resp.intent, CompanionIntent.READ_TEXT)
            self.assertIn("Compact Oxford English Dictionary", ocr_resp.spoken_text)

            scan_resp = pipe.full_scan()
            self.assertEqual(scan_resp.intent, CompanionIntent.FULL_SCAN)
            self.assertIsNotNone(scan_resp.obstacle_alert)
            self.assertGreaterEqual(scan_resp.latency_ms, 0.0)

    def test_voice_loop_terminates_on_exit(self) -> None:
        with AICompanionPipeline(CompanionConfig(), simulate=True, silent_tts=True) as pipe:
            responses = pipe.run_voice_loop(max_turns=10)
            self.assertEqual(len(responses), 5)
            self.assertTrue(responses[-1].should_exit)

    def test_cli_json_scan_and_demo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--simulate", "--json", "scan"])
        self.assertEqual(code, 0)
        # Last JSON block in stdout
        output = buf.getvalue()
        json_start = output.find("{")
        payload = json.loads(output[json_start:])
        self.assertEqual(payload["intent"], "full_scan")
        self.assertIn("obstacle", payload)


if __name__ == "__main__":
    unittest.main()
