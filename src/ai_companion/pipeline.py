"""Central multimodal orchestrator uniting Vision, OCR, Sensors, NLP, and TTS."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_companion.audio.intent_router import CompanionIntent, IntentRouter
from ai_companion.audio.speech_input import SpeechInput
from ai_companion.audio.tts_engine import ConsoleTTSBackend, TTSEngine
from ai_companion.config import CompanionConfig
from ai_companion.logging_utils import get_logger
from ai_companion.security.privacy import PrivacyGuard
from ai_companion.sensors.ultrasonic import (
    ObstacleAlert,
    SimulatedUltrasonicBackend,
    UltrasonicSensor,
)
from ai_companion.vision.camera import CameraSource, SimulatedCamera, create_camera
from ai_companion.vision.face_recognizer import (
    FaceMatch,
    FaceRecognizer,
    SimulatedFaceBackend,
    format_face_matches_for_speech,
)
from ai_companion.vision.object_detector import (
    Detection,
    ObjectDetector,
    SimulatedObjectDetectorBackend,
    format_detections_for_speech,
)
from ai_companion.vision.ocr_engine import OCREngine, OCRResult, SimulatedOCRBackend

logger = get_logger(__name__)


@dataclass(slots=True)
class PipelineResponse:
    """Structured response produced by executing an assistive action."""

    intent: CompanionIntent
    spoken_text: str
    latency_ms: float
    ocr_result: OCRResult | None = None
    detections: list[Detection] = field(default_factory=list)
    face_matches: list[FaceMatch] = field(default_factory=list)
    obstacle_alert: ObstacleAlert | None = None
    should_exit: bool = False


class AICompanionPipeline:
    """End-to-end multimodal assistive pipeline for visually impaired users."""

    def __init__(
        self,
        config: CompanionConfig | None = None,
        *,
        simulate: bool = False,
        image_path: str | Path | None = None,
        camera: CameraSource | None = None,
        ocr_engine: OCREngine | None = None,
        object_detector: ObjectDetector | None = None,
        face_recognizer: FaceRecognizer | None = None,
        ultrasonic_sensor: UltrasonicSensor | None = None,
        tts_engine: TTSEngine | None = None,
        speech_input: SpeechInput | None = None,
        intent_router: IntentRouter | None = None,
        silent_tts: bool = False,
    ) -> None:
        self.config = config or CompanionConfig()
        self.simulate = simulate
        self.privacy = PrivacyGuard(self.config.privacy)
        self.router = intent_router or IntentRouter()

        if camera is not None:
            self.camera = camera
        elif simulate and image_path is None:
            self.camera = SimulatedCamera()
        else:
            self.camera = create_camera(
                self.config.camera,
                image_path=image_path,
                simulate=simulate,
            )

        if ocr_engine is not None:
            self.ocr = ocr_engine
        elif simulate:
            self.ocr = OCREngine(self.config.ocr, backend=SimulatedOCRBackend())
        else:
            self.ocr = OCREngine(self.config.ocr)

        if object_detector is not None:
            self.detector = object_detector
        elif simulate:
            self.detector = ObjectDetector(
                self.config.object_detection,
                backend=SimulatedObjectDetectorBackend(),
            )
        else:
            self.detector = ObjectDetector(self.config.object_detection)

        if face_recognizer is not None:
            self.face_recognizer = face_recognizer
        elif simulate:
            self.face_recognizer = FaceRecognizer(
                self.config.face_recognition,
                backend=SimulatedFaceBackend(),
            )
        else:
            self.face_recognizer = FaceRecognizer(self.config.face_recognition)

        if ultrasonic_sensor is not None:
            self.ultrasonic = ultrasonic_sensor
        elif simulate:
            self.ultrasonic = UltrasonicSensor(
                self.config.ultrasonic,
                backend=SimulatedUltrasonicBackend(),
            )
        else:
            self.ultrasonic = UltrasonicSensor(self.config.ultrasonic)

        if tts_engine is not None:
            self.tts = tts_engine
        elif silent_tts:
            self.tts = TTSEngine(
                self.config.audio,
                backend=ConsoleTTSBackend(echo=False),
                allow_cloud_tts=self.config.privacy.allow_cloud_tts,
            )
        else:
            self.tts = TTSEngine(
                self.config.audio,
                allow_cloud_tts=self.config.privacy.allow_cloud_tts,
            )

        self.speech_input = speech_input or SpeechInput(self.config.audio)

    def read_text(self, speak: bool = True) -> PipelineResponse:
        """Capture a frame, run OCR, and read recognized text aloud."""
        start = time.perf_counter()
        packet = self.camera.capture()
        ocr_res = self.ocr.read(packet)

        if ocr_res.cleaned_text:
            text_to_speak = ocr_res.cleaned_text.replace("\n", ". ")
            if ocr_res.lighting_warning:
                text_to_speak = f"{ocr_res.lighting_warning} {text_to_speak}"
        else:
            text_to_speak = "No readable text detected in the captured image."

        spoken = self.tts.speak(text_to_speak) if speak else text_to_speak
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PipelineResponse(
            intent=CompanionIntent.READ_TEXT,
            spoken_text=spoken,
            latency_ms=elapsed_ms,
            ocr_result=ocr_res,
        )

    def read_bus_info(self, speak: bool = True) -> PipelineResponse:
        """Capture a frame and prioritize transit / bus route numbers."""
        start = time.perf_counter()
        packet = self.camera.capture()
        ocr_res = self.ocr.read(packet)

        if ocr_res.bus_routes:
            summary = "Bus and departure details: " + "; ".join(ocr_res.bus_routes)
        elif ocr_res.cleaned_text:
            summary = "No bus route detected, reading text: " + ocr_res.cleaned_text.replace(
                "\n", ". "
            )
        else:
            summary = "No bus number or departure information found."

        spoken = self.tts.speak(summary) if speak else summary
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PipelineResponse(
            intent=CompanionIntent.READ_BUS,
            spoken_text=spoken,
            latency_ms=elapsed_ms,
            ocr_result=ocr_res,
        )

    def detect_objects(self, speak: bool = True) -> PipelineResponse:
        """Detect objects in the current camera frame and announce spatial hints."""
        start = time.perf_counter()
        packet = self.camera.capture()
        detections = self.detector.detect(packet)
        summary = format_detections_for_speech(detections)
        spoken = self.tts.speak(summary) if speak else summary
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PipelineResponse(
            intent=CompanionIntent.DETECT_OBJECTS,
            spoken_text=spoken,
            latency_ms=elapsed_ms,
            detections=detections,
        )

    def identify_person(self, speak: bool = True) -> PipelineResponse:
        """Recognize familiar faces in the current camera frame."""
        start = time.perf_counter()
        packet = self.camera.capture()
        matches = self.face_recognizer.recognize(packet)
        summary = format_face_matches_for_speech(matches)
        spoken = self.tts.speak(summary) if speak else summary
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PipelineResponse(
            intent=CompanionIntent.IDENTIFY_PERSON,
            spoken_text=spoken,
            latency_ms=elapsed_ms,
            face_matches=matches,
        )

    def check_obstacle(self, speak: bool = True) -> PipelineResponse:
        """Sample ultrasonic/LiDAR distance sensor and emit proximity warning."""
        start = time.perf_counter()
        alert = self.ultrasonic.check_obstacle()
        spoken = self.tts.speak(alert.message) if speak else alert.message
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PipelineResponse(
            intent=CompanionIntent.CHECK_OBSTACLE,
            spoken_text=spoken,
            latency_ms=elapsed_ms,
            obstacle_alert=alert,
        )

    def full_scan(self, speak: bool = True) -> PipelineResponse:
        """Perform a fused multimodal scan: proximity + objects + faces + OCR."""
        start = time.perf_counter()
        alert = self.ultrasonic.check_obstacle()
        packet = self.camera.capture()
        detections = self.detector.detect(packet)
        matches = self.face_recognizer.recognize(packet)
        ocr_res = self.ocr.read(packet)

        parts = [alert.message, format_detections_for_speech(detections)]
        if matches:
            parts.append(format_face_matches_for_speech(matches))
        if ocr_res.cleaned_text:
            parts.append("Visible text says: " + ocr_res.cleaned_text.replace("\n", ". "))

        combined = " ".join(parts)
        spoken = self.tts.speak(combined) if speak else combined
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PipelineResponse(
            intent=CompanionIntent.FULL_SCAN,
            spoken_text=spoken,
            latency_ms=elapsed_ms,
            ocr_result=ocr_res,
            detections=detections,
            face_matches=matches,
            obstacle_alert=alert,
        )

    def handle_command(self, utterance: str, speak: bool = True) -> PipelineResponse:
        """Route a natural-language voice command to the matching subsystem."""
        prediction = self.router.classify(utterance)
        prefix = self.router.build_supportive_prefix(prediction)

        if prediction.intent == CompanionIntent.READ_TEXT:
            res = self.read_text(speak=False)
        elif prediction.intent == CompanionIntent.READ_BUS:
            res = self.read_bus_info(speak=False)
        elif prediction.intent == CompanionIntent.DETECT_OBJECTS:
            res = self.detect_objects(speak=False)
        elif prediction.intent == CompanionIntent.IDENTIFY_PERSON:
            res = self.identify_person(speak=False)
        elif prediction.intent == CompanionIntent.CHECK_OBSTACLE:
            res = self.check_obstacle(speak=False)
        elif prediction.intent == CompanionIntent.FULL_SCAN:
            res = self.full_scan(speak=False)
        elif prediction.intent == CompanionIntent.HELP:
            res = PipelineResponse(
                intent=CompanionIntent.HELP,
                spoken_text=(
                    "You can say: read text, bus number, detect object, "
                    "identify person, check obstacle, full scan, or exit."
                ),
                latency_ms=0.1,
            )
        elif prediction.intent == CompanionIntent.GREETING:
            res = PipelineResponse(
                intent=CompanionIntent.GREETING,
                spoken_text="Hello! I am your AI companion. How can I assist you today?",
                latency_ms=0.1,
            )
        elif prediction.intent == CompanionIntent.EXIT:
            res = PipelineResponse(
                intent=CompanionIntent.EXIT,
                spoken_text="Goodbye. Stay safe.",
                latency_ms=0.1,
                should_exit=True,
            )
        else:
            res = PipelineResponse(
                intent=CompanionIntent.UNKNOWN,
                spoken_text=(
                    "Sorry, I did not catch that. Say help to hear available commands."
                ),
                latency_ms=0.1,
            )

        final_text = f"{prefix}{res.spoken_text}".strip()
        res.spoken_text = self.tts.speak(final_text) if speak else final_text
        return res

    def run_voice_loop(self, max_turns: int = 10) -> list[PipelineResponse]:
        """Run a hands-free voice command loop up to `max_turns` or until exit."""
        responses: list[PipelineResponse] = []
        for _ in range(max_turns):
            utterance = self.speech_input.listen()
            if not utterance:
                continue
            resp = self.handle_command(utterance, speak=True)
            responses.append(resp)
            if resp.should_exit:
                break
        return responses

    def close(self) -> None:
        """Release camera and GPIO sensor resources."""
        self.camera.close()
        self.ultrasonic.close()

    def __enter__(self) -> AICompanionPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
