# System Architecture

## 1. Design Philosophy

The **Artificial Intelligence Companion for Visually Impaired** follows a **modular, hardware-abstracted, privacy-first** architecture built in Python:

1. **Separation of Concerns:** Vision, sensor acquisition, natural-language intent routing, speech synthesis, and privacy enforcement live in independent subpackages under `src/ai_companion/`.
2. **Backend Abstraction for Edge & CI Portability:** Every hardware- or model-dependent subsystem (`CameraSource`, `OCRBackend`, `ObjectDetectorBackend`, `FaceRecognitionBackend`, `DistanceBackend`, `TTSBackend`, `SpeechBackend`) defines an abstract interface with automatic fallback to deterministic simulated backends when running without physical Raspberry Pi peripherals.
3. **Offline-First & Ephemeral Execution:** OCR (`pytesseract`), object detection (`YOLOv8n`), face matching (`face_recognition`), and speech output (`pyttsx3`) execute locally by default. Raw camera frames remain in memory (`privacy.ephemeral_frames = true`) unless explicitly configured otherwise.

---

## 2. End-to-End Execution Flow

```mermaid
sequenceDiagram
    actor User
    participant Mic as Voice / GPIO Button
    participant NLP as IntentRouter
    participant Pipe as AICompanionPipeline
    participant Cam as CameraSource
    participant Vision as Preprocessor + OCR / YOLO / Face
    participant US as UltrasonicSensor
    participant TTS as TTSEngine

    User->>Mic: Speaks "read text" or presses button
    Mic->>NLP: Transcribed utterance
    NLP-->>Pipe: CompanionIntent.READ_TEXT (confidence, sentiment)
    Pipe->>Cam: capture()
    Cam-->>Pipe: FramePacket
    Pipe->>Vision: preprocess -> OCR / detect / recognize
    Vision-->>Pipe: OCRResult (text, bus_routes, lighting_warning)
    opt Full Scan or Obstacle Check
        Pipe->>US: check_obstacle()
        US-->>Pipe: ObstacleAlert (distance_cm, severity, interval)
    end
    Pipe->>TTS: speak(formatted_guidance)
    TTS-->>User: Spoken audio via earphones / speaker
```

---

## 3. Subsystem Breakdown

### 3.1 Vision Subsystem (`ai_companion.vision`)
- **`camera.py` (`CameraSource`)**:
  - `OpenCVCamera`: Connects to local USB webcams (`source="0"`) or Wi-Fi `ESP32-CAM` MJPEG streams (`http://192.168.4.1:81/stream`).
  - `ImageFileCamera`: Loads static `.jpg`/`.png` frames for reproducible offline testing.
  - `SimulatedCamera`: Emits realistic bus departure boards, book pages, and indoor corridor scenes for CI/demo runs.
- **`preprocessing.py` (`ImagePreprocessor`)**:
  - Converts BGR frames to grayscale, estimates mean scene brightness (`low_light < 65`, `normal`, `overexposed > 220`), upscales small regions (`cv2.INTER_CUBIC`), applies edge-preserving `bilateralFilter` denoising, boosts contrast via adaptive `CLAHE` (higher clip limit in low-light), and applies `ADAPTIVE_THRESH_GAUSSIAN_C`.
- **`ocr_engine.py` (`OCREngine`)**:
  - Wraps Tesseract (`--oem 3 --psm 6`) with word-level confidence filtering (`min_confidence >= 40`).
  - Runs `extract_bus_and_transit_info()` regex heuristics to isolate transit times, platform numbers, and bus routes from noisy signboard OCR output.
- **`object_detector.py` (`ObjectDetector`)**:
  - Supports Ultralytics `YOLOv8n` inference.
  - Maps horizontal bounding-box centers into directional audio cues (`"on your left"`, `"ahead"`, `"on your right"`) and ranks detections by navigation hazard priority (`bus/car > person/stairs > door/chair`).
- **`face_recognizer.py` (`FaceRecognizer`)**:
  - Matches detected faces against locally enrolled reference images in `data/known_faces/` using Euclidean embedding distance (`tolerance = 0.55`).

### 3.2 Sensor Subsystem (`ai_companion.sensors`)
- **`ultrasonic.py` (`UltrasonicSensor`)**:
  - Implements pulse-echo timing for the HC-SR04 sensor on Raspberry Pi BCM pins (`TRIG=23`, `ECHO=24`) using:
    $$d\text{ (cm)} = \frac{\Delta t \times 34300}{2} = \Delta t \times 17150$$
  - Maps distance to severity tiers (`clear > 150 cm`, `caution <= 150 cm`, `danger <= 50 cm`, `critical <= 25 cm`) and computes progressive alert intervals from `1.5 s` down to `0.2 s` as obstacles approach.

### 3.3 Audio & NLP Subsystem (`ai_companion.audio`)
- **`intent_router.py` (`IntentRouter`)**:
  - Lightweight deterministic keyword/intent classifier mapping natural spoken requests (`"read text"`, `"check bus number"`, `"what is around me"`, `"who is there"`, `"is the path safe"`) to `CompanionIntent` actions, with stress-keyword sentiment detection to prepend calm guidance.
- **`tts_engine.py` (`TTSEngine`)**:
  - Prefers offline `pyttsx3` (zero network latency), supports opt-in `gTTS` when `privacy.allow_cloud_tts` is enabled, and falls back to `ConsoleTTSBackend` in headless CI environments.

### 3.4 Privacy & Security (`ai_companion.security`)
- **`privacy.py` (`PrivacyGuard`)**:
  - Enforces ephemeral in-memory frame processing, temporary file cleanup, and deterministic SHA-256 pseudonymization for audit logs.
