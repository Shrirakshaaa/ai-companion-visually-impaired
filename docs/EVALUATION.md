# Experimental Evaluation, Observations & Limitations

This document summarizes the qualitative and quantitative evaluation criteria for the **AI Companion for Visually Impaired** prototype, alongside known technical limitations and planned improvements.

---

## 1. Functional Test Scenarios Evaluated

| Scenario | Input Source | Pipeline Path | Observed Behavior |
| --- | --- | --- | --- |
| **Public Transit / Bus Departure Reading** | Station departure display / signboard | `Camera -> Preprocessor -> Tesseract OCR -> Bus Route Parser -> TTS` | Isolates departure times, routes, and status lines (e.g., `11:45 Exeter St David's Bus On time`) and speaks them sequentially. |
| **Printed Book & Product Labels** | Dictionary cover / keyboard packaging | `Camera -> Grayscale + CLAHE + Threshold -> Tesseract OCR -> pyttsx3` | Produces clean multi-line extraction under uniform indoor lighting. |
| **Obstacle Proximity Alerting** | HC-SR04 Ultrasonic Sensor (`23/24`) | `GPIO Pulse -> Distance (cm) -> Tier Classifier -> Progressive Audio` | Triggers faster alert intervals (`1.5 s` down to `0.2 s`) as obstacles approach inside `150 cm -> 50 cm -> 25 cm`. |
| **Object & Face Awareness** | Camera stream + `data/known_faces/` | `YOLOv8n / face_recognition -> Spatial Hint -> TTS` | Announces prioritized obstacles with directional cues (`on your left`, `ahead`, `on your right`) and recognized familiar names. |
| **Automated Software Verification** | CI / `unittest` suite | `tests/test_*.py` | Verifies preprocessing math, transit regex parsing, spatial hints, distance physics, NLP routing, privacy cleanup, and CLI JSON output. |

---

## 2. Reproducible Pipeline & Parser Benchmarks

Run the built-in benchmark harness to measure orchestration overhead, NLP intent routing accuracy, and bus-schedule extraction F1:

```bash
python scripts/benchmark.py --iterations 100
```

Measured baseline (`Python 3.13`, simulated backends, `100` iterations per stage):

| Stage | Mean (ms) | p95 (ms) | Max (ms) |
| --- | --- | --- | --- |
| `ocr_read` | `0.084` | `0.202` | `0.679` |
| `bus_parser` | `0.066` | `0.100` | `0.142` |
| `object_detect` | `0.024` | `0.032` | `0.110` |
| `face_id` | `0.022` | `0.047` | `0.163` |
| `ultrasonic` | `0.020` | `0.042` | `0.091` |
| `full_scan` | `0.119` | `0.181` | `0.275` |

- **IntentRouter Accuracy (15-utterance evaluation fixture):** `15/15` (`100.0%`)
- **Transit / Bus-Schedule Parser (fixture evaluation):** `Precision = 1.00`, `Recall = 1.00`, `F1 = 100.0%`

> **Note:** The timings above isolate software orchestration, regex parsing, proximity math, and NLP routing overhead (excluding external camera I/O, Tesseract OCR binary execution, and neural inference latency on hardware).

---

## 3. Known Limitations (Observed During Prototyping)

1. **Lighting & Glare Sensitivity:** OCR accuracy drops significantly under low ambient illumination, harsh shadows, or glossy screen glare. The preprocessing pipeline mitigates moderate contrast loss via `CLAHE`, and explicitly warns the user when `mean_brightness < 65` or `> 220`.
2. **Handwritten & Stylized Text:** Standard Tesseract (`eng`) performs reliably on printed sans-serif/serif text but degrades on cursive handwriting or heavily skewed text lines.
3. **Edge Compute Latency on Raspberry Pi 3B:** Running full-resolution YOLOv8 + face encoding + Tesseract sequentially on a quad-core ARM Cortex-A53 (`1 GB` RAM on Pi 3B) introduces noticeable inference latency. Using `640x480` frames, `yolov8n`, or quantized NCNN/TFLite MobileNet-SSD models keeps latency practical for on-demand triggers.
4. **Ultrasonic Beam Geometry:** Single-sensor HC-SR04 covers a ~15° forward cone; narrow obstacles outside the camera/sensor FOV (or drop-offs such as downward stairs) are not reliably detected without multi-angle sensors or depth cameras.
5. **Language Coverage:** Current voice commands and OCR defaults target English (`eng`).

---

## 4. Future Engineering Roadmap

- **Quantized Edge Inference:** Export object detection models to ONNX / TFLite INT8 / NCNN for sub-150 ms inference on Raspberry Pi 4 / 5.
- **Offline Multilingual Speech & OCR:** Integrate `Vosk` offline STT + multi-language Tesseract traineddata (`deu`, `kan`, `hin`, `eng`) for non-English environments.
- **Depth / Multi-Zone Sensing:** Replace single-point ultrasonic sensing with multi-zone Time-of-Flight (`VL53L5CX`) or compact LiDAR for stair/drop-off detection.
- **BLE Companion App:** Expose low-energy telemetry and face-enrollment management to a mobile accessibility app.
