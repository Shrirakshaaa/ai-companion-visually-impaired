# Artificial Intelligence Companion for Visually Impaired

[![CI](https://github.com/Shrirakshaaa/ai-companion-visually-impaired/actions/workflows/ci.yml/badge.svg)](https://github.com/Shrirakshaaa/ai-companion-visually-impaired/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular, edge-ready assistive system designed as wearable smart glasses and a portable Raspberry Pi companion to help visually impaired individuals access printed text, navigate obstacles safely, recognize objects and familiar faces, and interact hands-free via voice commands.

> **Academic Context:** B.E. Major Project Phase II (`BCI786`, 2025–2026) — Department of Computer Science & Engineering (AI & ML), Don Bosco Institute of Technology (DBIT), Bengaluru (Visvesvaraya Technological University).

---

## Key Capabilities

| Module | Implementation | Purpose |
| --- | --- | --- |
| **Camera Capture & Preprocessing** | OpenCV (`VideoCapture`), ESP32-CAM MJPEG stream, grayscale, bilateral denoising, CLAHE contrast boost, adaptive thresholding | Improves text & scene clarity across indoor, outdoor, and low-light conditions |
| **Optical Character Recognition (OCR)** | Tesseract OCR (`pytesseract`) + transit/bus-board schedule parser | Reads books, signboards, labels, and public transit/bus departure boards |
| **Real-Time Object Detection** | Ultralytics YOLOv8 (`yolov8n.pt`) with spatial direction hints (`on your left`, `ahead`, `on your right`) | Announces safety-critical objects (vehicles, people, doors, furniture) |
| **Facial Recognition** | Local `face_recognition` (dlib) encoding matcher over user-enrolled portraits | Identifies familiar people nearby with privacy-preserving local storage |
| **Obstacle Proximity Sensing** | HC-SR04 Ultrasonic / LiDAR sensor via `RPi.GPIO` with progressive alert intervals | Warns users at `150 cm` (caution), `50 cm` (danger), and `25 cm` (critical) |
| **Voice Assistant & TTS** | `SpeechRecognition` + rule-based NLP intent router + offline `pyttsx3` (optional `gTTS`) | Hands-free voice interaction (`"read text"`, `"bus number"`, `"detect object"`, `"identify person"`, `"check obstacle"`) |
| **Privacy-by-Design** | Ephemeral frame processing (no raw frames saved by default), local biometric store | Protects user privacy with offline-first execution |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs["Hardware / Simulated Inputs"]
        CAM["Camera Module<br/>(Webcam / ESP32-CAM)"]
        US["Ultrasonic / LiDAR<br/>(HC-SR04 GPIO 23/24)"]
        MIC["Voice / Button<br/>(Mic / GPIO 17)"]
    end

    subgraph Core["AI Companion Core (Raspberry Pi 3B / Desktop)"]
        PREP["Image Preprocessor<br/>(Grayscale, Denoise, CLAHE, Threshold)"]
        OCR["Tesseract OCR &<br/>Transit Parser"]
        DET["Object Detector<br/>(YOLOv8 / MobileNet-SSD)"]
        FACE["Local Face<br/>Recognizer"]
        PROX["Proximity Classifier<br/>(& Alert Interval Engine)"]
        NLP["NLP Intent Router &<br/>Empathy Prefix"]
        PIPE["Multimodal Pipeline<br/>Orchestrator"]
    end

    subgraph Output["Audio Feedback"]
        TTS["Text-to-Speech<br/>(pyttsx3 / gTTS)"]
        SPK["Bone-Conduction<br/>Earphones / Speaker"]
    end

    CAM --> PREP
    PREP --> OCR
    CAM --> DET
    CAM --> FACE
    US --> PROX
    MIC --> NLP

    NLP --> PIPE
    OCR --> PIPE
    DET --> PIPE
    FACE --> PIPE
    PROX --> PIPE

    PIPE --> TTS --> SPK
```

For detailed module interfaces, data flows, and design decisions, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Project Structure

```text
.
├── .github/workflows/ci.yml      # Automated Ruff lint + Pytest + CLI smoke CI
├── config/default_config.json    # Hardware pins, OCR/YOLO thresholds, privacy flags
├── data/
│   ├── known_faces/              # Local enrolled face portraits (encodings gitignored)
│   └── samples/                  # Synthetic OCR sample generator
├── docs/
│   ├── ARCHITECTURE.md           # Modular software architecture & data flow diagrams
│   ├── EVALUATION.md             # Test methodology, observations & honest limitations
│   ├── HARDWARE_SETUP.md         # Raspberry Pi 3B, ESP32-CAM & HC-SR04 wiring guide
│   └── REFERENCES.md             # Bibliography of 22 surveyed IEEE/academic works
├── scripts/
│   ├── benchmark.py              # Latency & accuracy benchmark harness
│   ├── demo_pipeline.py          # Standalone multimodal simulation walkthrough
│   └── pi_button_daemon.py       # Raspberry Pi GPIO 17 button + ultrasonic daemon
├── src/ai_companion/
│   ├── audio/                    # pyttsx3/gTTS synthesis, STT input, NLP intent router
│   ├── security/                 # Ephemeral frame guard & filename sanitization
│   ├── sensors/                  # HC-SR04 GPIO pulse timing & proximity classification
│   ├── vision/                   # Camera, preprocessing, OCR, YOLOv8, face recognition
│   ├── cli.py                    # Unified CLI (`ai-companion`)
│   ├── config.py                 # Typed dataclass config loader
│   ├── logging_utils.py          # Structured logging
│   └── pipeline.py               # Central AICompanionPipeline orchestrator
├── tests/                        # Unit & end-to-end integration test suite
├── Dockerfile                    # Reproducible containerized CLI & edge image
├── pyproject.toml                # PEP 621 package metadata & tool configuration
├── requirements.txt              # Desktop / core Python dependencies
└── requirements-pi.txt           # Raspberry Pi GPIO & camera dependencies
```

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/Shrirakshaaa/ai-companion-visually-impaired.git
cd ai-companion-visually-impaired

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Install package (core simulation & CLI work with zero heavy binaries)
pip install -e ".[dev]"
```

To enable full camera, Tesseract OCR, YOLOv8 object detection, and offline speech synthesis on desktop:

```bash
pip install -r requirements.txt
```

> **System Prerequisite for Real OCR:** Install the [Tesseract OCR binary](https://github.com/tesseract-ocr/tesseract) (`sudo apt install tesseract-ocr` on Raspberry Pi OS / Ubuntu, or UB Mannheim installer on Windows) and set `TESSERACT_CMD` if it is not on your `PATH`.

### 2. Run the Hardware-Free Simulation Demo

Every module provides a deterministic simulation backend so the entire pipeline can be evaluated without physical sensors:

```bash
ai-companion demo
```

Or inspect structured JSON output from a fused multimodal scan:

```bash
ai-companion --simulate --json scan
```

### 3. Run Against Real Images or Webcam

```bash
# Read text from a static signboard/document image
ai-companion --image path/to/signboard.jpg ocr

# Extract bus numbers / departure schedules
ai-companion --image path/to/bus_board.jpg bus

# Run live OpenCV preview loop (press 'z' to capture & speak OCR, 'q' to quit)
ai-companion webcam-key --key z

# Run Raspberry Pi GPIO push-button + ultrasonic daemon
python scripts/pi_button_daemon.py
```

### 4. Run Reproducible Benchmarks

```bash
python scripts/benchmark.py --iterations 100
```

### 5. Run with Docker

```bash
docker build -t ai-companion .
docker run --rm ai-companion demo
```

---

## Running Tests

The test suite uses Python's standard `unittest` framework (and runs cleanly under `pytest` as well):

```bash
# With pytest (recommended)
pytest

# Or with Python standard library only (zero external packages required)
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Documentation Index

- [Architecture & Module Design](docs/ARCHITECTURE.md)
- [Hardware Wiring & Raspberry Pi Setup](docs/HARDWARE_SETUP.md)
- [Evaluation, Latency Observations & Limitations](docs/EVALUATION.md)
- [Literature Survey References (22 IEEE Works)](docs/REFERENCES.md)
- [Contributing Guidelines](CONTRIBUTING.md)

---

## Authors & Acknowledgements

**Maintainer & Repository Owner:**
- **Shriraksha M** (`1DB22CI097`) — [GitHub @Shrirakshaaa](https://github.com/Shrirakshaaa)

**Project Team (Batch B-1, Dept. of CSE - AI & ML, DBIT Bengaluru):**
- **Sowravi V R** (`1DB22CI101`)
- **Sony D N** (`1DB22CI099`)
- **Shriraksha M** (`1DB22CI097`)
- **Pradeep A** (`1DB22CI078`)

**Faculty Guidance:**
- **Prof. Bharati Rathod** — Project Guide, Associate Professor, Dept. of CSE (AI & ML), DBIT
- **Dr. B. Kursheed** — Project Coordinator, Associate Professor, Dept. of CSE (AI & ML), DBIT
- **Dr. H. R. Shashidhar** — Professor & HOD, Dept. of CSE (AI & ML), DBIT

---

## License

Released under the [MIT License](LICENSE).
