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
- `f`: Toggle per-finger extension debug overlay (`T/I/M/R/P: 1/0`)
- `r`: Reset finger-tapping counters and timing metrics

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
- `detector.py` — MediaPipe Tasks `HandLandmarker` wrapper, model downloader, and OpenCV drawing helpers
- `gestures.py` — Scale-invariant 21-landmark gesture classifier and majority-vote temporal smoother
- `tests/test_gestures.py` — Unit tests for all preset gestures and smoothing

## Run Tests

No webcam or MediaPipe download is needed to test the gesture classifier:

```bash
python3 -m unittest discover -s tests -v
```
