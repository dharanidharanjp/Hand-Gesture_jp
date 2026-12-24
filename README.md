# Hand Gesture Detector

Real-time webcam hand gesture detection using **OpenCV** and the modern **MediaPipe Tasks `HandLandmarker` API** (works on Python 3.13+ without deprecated `mp.solutions`).

## Supported Gestures

| Gesture | Description |
| --- | --- |
| **Open Palm** | All five fingers extended |
| **Fist** | All four non-thumb fingers curled, thumb tucked |
| **Thumbs Up** | Thumb extended upward, other four fingers curled |
| **Thumbs Down** | Thumb extended downward, other four fingers curled |
| **Peace** | Index and middle extended, ring and pinky curled |
| **Pointing** | Index extended, middle/ring/pinky curled |
| **OK** | Thumb tip pinching index tip, middle/ring/pinky extended |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 main.py
```

On Raspberry Pi with a CSI camera (such as `imx296`), `main.py` automatically falls back to `rpicam-vid` MJPEG streaming when OpenCV `VideoCapture` cannot read frames. If running from a terminal over SSH or headless shell, prefix with `DISPLAY=:0`:

```bash
DISPLAY=:0 .venv/bin/python main.py
```

On the first run, `main.py` automatically downloads Google's `hand_landmarker.task` model into `models/hand_landmarker.task`.

### Controls

- `q` or `Esc`: Quit
- `f`: Toggle per-finger joint labels (`W`, `T1–T4`, `I1–I4`, `M1–M4`, `R1–R4`, `P1–P4`)
- `v`: Toggle facial-part labels on the live video feed
- `r`: Reset finger-tapping counters and timing metrics

### Face Detection & Facial-Part Identification

Enabled by default alongside hand tracking using MediaPipe Tasks `FaceLandmarker` (auto-downloads `models/face_landmarker.task`):

- Identifies and color-codes **Face Oval**, **Left/Right Eyebrow**, **Left/Right Eye**, **Left/Right Iris**, **Nose**, and **Mouth**.
- Displays live **normalized part centers**, **left/right eye & mouth ratios**, **blink count**, **head pose** (`Left`/`Right`/`Up`/`Down`/`Center`), and **DROWSY / YAWN** alerts in the dashboard.
- Pass `--no-face` to disable face detection, `--max-faces 2` to track multiple faces, `--face-stride 2` to trade face update rate for higher FPS, or `--drowsy-seconds 1.5` to tune drowsiness timing.

### Live Web Dashboard (Optional)

Stream the combined AI Hand & Face Dashboard to any browser on your local network using Python's built-in HTTP server (no extra packages needed):

```bash
DISPLAY=:0 .venv/bin/python main.py --web --web-port 8080
```

### Finger-Tapping & Live Position Telemetry

- Tracks live normalized `(x, y)` coordinates and motion trails for thumb and index fingertips.
- Detects both **thumb-to-finger pinch taps** and **vertical surface/air micro-taps** across index, middle, ring, and pinky fingers.
- Displays live movement level (`Still` / `Subtle` / `Active`), tap counts, tap rate (`Hz`), tap amplitude, inter-tap interval (`ITI` in ms), and a real-time aperture sparkline.

### Useful Flags

```bash
python3 main.py --camera 1 --max-hands 1 --smooth-window 5
python3 main.py --no-mirror --model /path/to/hand_landmarker.task --no-download
python3 main.py --picam --fps 60 --infer-width 640 --enhance-contrast
python3 main.py --log session.csv
```

### Raspberry Pi 5 GPIO Triggering (0–5 Fingers)

Enable live GPIO control via `gpiozero` / `lgpio` (default BCM pins: `17 27 22 23 24`):

```bash
# Bar-graph mode: 0 fingers = all OFF, 3 fingers = first 3 pins ON, 5 = all ON
DISPLAY=:0 .venv/bin/python main.py --gpio

# Per-finger mode (Thumb->17, Index->27, Middle->22, Ring->23, Pinky->24)
DISPLAY=:0 .venv/bin/python main.py --gpio --gpio-mode finger

# One-hot relay mode with active-low relay board
DISPLAY=:0 .venv/bin/python main.py --gpio --gpio-mode onehot --active-low --gpio-pins 17 27 22 23 24
```

## Project Structure

- `main.py` — Live webcam capture loop, FPS HUD, and keyboard controls
- `detector.py` — MediaPipe Tasks `HandLandmarker` wrapper, model downloader, and dashboard renderer
- `face_detector.py` — MediaPipe Tasks `FaceLandmarker` wrapper, facial-part identification, and blink/drowsy/yawn/head-pose tracking
- `web_stream.py` — Built-in HTTP MJPEG server for viewing the live dashboard in a browser
- `gestures.py` — Scale-invariant 21-landmark gesture classifier and majority-vote temporal smoother
- `gpio_io.py` — Raspberry Pi 5 GPIO controller (`gpiozero` / `lgpio`)
- `tests/test_gestures.py` — Unit tests for preset gestures, smoothing, and finger-tap tracking
- `tests/test_face.py` — Unit tests for facial-part summarization and eye/mouth ratios
- `tests/test_gpio.py` — Unit tests for Raspberry Pi 5 GPIO mapping and debouncing

## Run Tests

No webcam or MediaPipe download is needed to test the gesture classifier:

```bash
python3 -m unittest discover -s tests -v
```
