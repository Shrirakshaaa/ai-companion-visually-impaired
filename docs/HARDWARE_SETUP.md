# Hardware Setup & Raspberry Pi Deployment Guide

This guide describes the physical prototype hardware assembly (3D-printed smart-glasses frame + Raspberry Pi 3B processing unit) and how to deploy the software on Raspberry Pi OS.

---

## 1. Bill of Materials (Prototype)

| Component | Recommended Specification | Role |
| --- | --- | --- |
| **Single-Board Computer** | Raspberry Pi 3B / 3B+ / 4 (4 GB RAM recommended for YOLO) | Central edge inference & audio unit |
| **Camera Module** | USB Webcam (`640x480`) or `ESP32-CAM` Wi-Fi MJPEG module | Captures surroundings, text & faces |
| **Distance Sensor** | `HC-SR04` Ultrasonic Sensor (or VL53L0X LiDAR) | Obstacle proximity measurement (`2 cm – 400 cm`) |
| **Audio Output** | Bone-conduction earphones or 3.5 mm / Bluetooth headset | Delivers TTS feedback without blocking ambient sound |
| **Input Trigger** | Tactile push button + USB/Bluetooth microphone | Triggers OCR read or hands-free voice commands |
| **Power Supply** | `5V / 2.5A` rechargeable Li-Ion power bank | Portable wearable operation |
| **Enclosure** | Custom 3D-printed smart-glasses frame + Pi protective case | Lightweight wearable mounting |

---

## 2. GPIO Wiring Reference (Raspberry Pi BCM Pinout)

> [!CAUTION]
> The HC-SR04 `ECHO` pin outputs **5V**, whereas Raspberry Pi GPIO pins are **3.3V-only**. Always use a voltage divider (`1 kΩ` + `2 kΩ` resistors) between `ECHO` and `GPIO 24` to protect the Pi.

| Peripheral | Pin / Signal | Raspberry Pi Physical Pin | BCM GPIO | Notes |
| --- | --- | --- | --- | --- |
| **HC-SR04 Ultrasonic** | `VCC` | Pin 2 (`5V`) | — | Power rail |
| **HC-SR04 Ultrasonic** | `GND` | Pin 6 (`GND`) | — | Common ground |
| **HC-SR04 Ultrasonic** | `TRIG` | Pin 16 | `GPIO 23` | `10 µs` trigger pulse output |
| **HC-SR04 Ultrasonic** | `ECHO` | Pin 18 | `GPIO 24` | Via `1 kΩ / 2 kΩ` 5V→3.3V divider |
| **OCR Trigger Button** | Terminal A | Pin 11 | `GPIO 17` | Internal pull-up enabled in software |
| **OCR Trigger Button** | Terminal B | Pin 9 (`GND`) | — | Active-low press trigger |

---

## 3. Raspberry Pi OS Installation

```bash
# 1. Update OS & install system packages (Tesseract + eSpeak + OpenCV deps)
sudo apt update && sudo apt upgrade -y
sudo apt install -y tesseract-ocr tesseract-ocr-eng espeak libespeak1 python3-venv

# 2. Clone repository and create virtual environment
git clone https://github.com/Shrirakshaaa/ai-companion-visually-impaired.git
cd ai-companion-visually-impaired
python3 -m venv .venv
source .venv/bin/activate

# 3. Install Python dependencies + Pi GPIO packages
pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
pip install -r requirements-pi.txt

# 4. Run the hardware button + ultrasonic daemon
python scripts/pi_button_daemon.py
```

---

## 4. Using ESP32-CAM Over Wi-Fi

If using an `ESP32-CAM` mounted on the glasses frame instead of a wired USB webcam, update `config/default_config.json`:

```json
{
  "camera": {
    "backend": "esp32",
    "esp32_stream_url": "http://192.168.4.1:81/stream"
  }
}
```

Then run:

```bash
ai-companion --config config/default_config.json scan
```
