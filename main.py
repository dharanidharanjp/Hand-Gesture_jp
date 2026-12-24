"""Real-time webcam hand gesture detector using OpenCV and MediaPipe Tasks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from detector import (
    DEFAULT_MODEL_PATH,
    HandDetector,
    draw_hand_overlay,
    draw_motion_overlay,
    render_dashboard,
)
from face_detector import (
    DEFAULT_FACE_MODEL_PATH,
    FaceDetector,
    FaceMetricsTracker,
    draw_face_overlay,
)
from gestures import (
    FingerTapTracker,
    GestureResult,
    GestureSmoother,
    HandIDTracker,
    HandLandmarkSmoother,
    classify_gesture,
)
from gpio_io import DEFAULT_GPIO_PINS, FingerGPIOController, GPIO_MODES
from web_stream import MJPEGStreamServer


class RpiCamCapture:
    """Thread-buffered VideoCapture wrapper around `rpicam-vid` MJPEG stream."""

    def __init__(
        self,
        width: int,
        height: int,
        camera: int = 0,
        framerate: int = 60,
        shutter_us: int | None = None,
        gain: float | None = None,
    ) -> None:
        self.width = max(64, (width // 2) * 2)
        self.height = max(16, (height // 2) * 2)
        cmd = [
            "rpicam-vid",
            "-t", "0",
            "--camera", str(camera),
            "--width", str(self.width),
            "--height", str(self.height),
            "--framerate", str(framerate),
            "--codec", "mjpeg",
            "--flush",
            "--nopreview",
            "-o", "-",
        ]
        if shutter_us is not None:
            cmd.extend(["--shutter", str(shutter_us)])
        if gain is not None:
            cmd.extend(["--gain", str(gain)])
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._last_read_seq = 0
        self._stopped = False
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

    def _reader_loop(self) -> None:
        buf = bytearray()
        stdout = self._proc.stdout
        if stdout is None:
            with self._cond:
                self._stopped = True
                self._cond.notify_all()
            return

        read_fn = getattr(stdout, "read1", stdout.read)
        while not self._stopped:
            chunk = read_fn(65536)
            if not chunk:
                break
            buf.extend(chunk)

            # Extract all complete JPEG frames, keeping only the newest one.
            newest_jpeg: bytes | None = None
            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    buf.clear()
                    break
                if start > 0:
                    del buf[:start]
                end = buf.find(b"\xff\xd9", 2)
                if end == -1:
                    break
                newest_jpeg = bytes(buf[: end + 2])
                del buf[: end + 2]

            if newest_jpeg is not None:
                with self._cond:
                    self._latest_jpeg = newest_jpeg
                    self._frame_seq += 1
                    self._cond.notify_all()

        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def read(self):
        with self._cond:
            timeout = 3.0 if self._last_read_seq == 0 else 1.0
            if self._frame_seq == self._last_read_seq and not self._stopped:
                self._cond.wait(timeout=timeout)
            if self._latest_jpeg is None or (self._stopped and self._frame_seq == self._last_read_seq):
                return False, None
            jpeg = self._latest_jpeg
            self._last_read_seq = self._frame_seq

        arr = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        self._reader.join(timeout=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect hand gestures in real time from a live webcam feed."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--max-hands", type=int, default=2, help="Max hands to track (default: 2)")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="Minimum hand detection confidence in [0, 1] (default: 0.6)",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=7,
        help="Number of frames for majority-vote smoothing (default: 7)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to hand_landmarker.task model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not automatically download hand_landmarker.task if missing",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie-view mirroring",
    )
    parser.add_argument(
        "--picam",
        action="store_true",
        help="Use Raspberry Pi CSI camera via rpicam-vid instead of OpenCV VideoCapture",
    )
    parser.add_argument(
        "--infer-width",
        type=int,
        default=640,
        help="Resize width for MediaPipe inference (0 disables resizing, default: 640)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target capture framerate for rpicam-vid (default: 60)",
    )
    parser.add_argument(
        "--shutter",
        type=int,
        default=None,
        help="Optional rpicam-vid shutter speed in microseconds",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=None,
        help="Optional rpicam-vid analog gain",
    )
    parser.add_argument(
        "--enhance-contrast",
        action="store_true",
        help="Apply CLAHE contrast enhancement before inference (useful in dim light)",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional CSV file path to log live fingertip position and tap telemetry",
    )
    parser.add_argument(
        "--gpio",
        action="store_true",
        help="Enable Raspberry Pi 5 GPIO outputs driven by finger count (0-5)",
    )
    parser.add_argument(
        "--gpio-pins",
        type=int,
        nargs=5,
        default=list(DEFAULT_GPIO_PINS),
        metavar=("P1", "P2", "P3", "P4", "P5"),
        help=f"5 BCM GPIO pins (default: {' '.join(map(str, DEFAULT_GPIO_PINS))})",
    )
    parser.add_argument(
        "--gpio-mode",
        choices=GPIO_MODES,
        default="bar",
        help="GPIO mapping mode: bar (0-5 level), finger (per-finger), onehot (1-5 select)",
    )
    parser.add_argument(
        "--active-low",
        action="store_true",
        help="Invert GPIO logic for active-low relay boards",
    )
    parser.add_argument(
        "--gpio-hold",
        type=int,
        default=4,
        help="Consecutive frames required before switching GPIO state (default: 4)",
    )
    parser.add_argument(
        "--gpio-timeout",
        type=float,
        default=1.5,
        help="Seconds with no hand before turning all GPIO pins OFF (0 disables, default: 1.5)",
    )
    parser.add_argument(
        "--no-face",
        action="store_true",
        help="Disable face detection and facial-part identification",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=1,
        help="Max faces to detect (default: 1)",
    )
    parser.add_argument(
        "--face-model",
        type=Path,
        default=DEFAULT_FACE_MODEL_PATH,
        help=f"Path to face_landmarker.task model (default: {DEFAULT_FACE_MODEL_PATH})",
    )
    parser.add_argument(
        "--face-stride",
        type=int,
        default=2,
        help="Run face inference every N frames to boost FPS (default: 2)",
    )
    parser.add_argument(
        "--drowsy-seconds",
        type=float,
        default=1.5,
        help="Seconds eyes must stay closed to raise DROWSY alert (default: 1.5)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Serve the live dashboard over HTTP as an MJPEG stream",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=8080,
        help="Port for the --web MJPEG dashboard server (default: 8080)",
    )
    return parser.parse_args()


def open_camera(args: argparse.Namespace):
    """Open an OpenCV VideoCapture or fall back to Raspberry Pi rpicam-vid."""
    if not args.picam:
        cap = cv2.VideoCapture(args.camera)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()

    if shutil.which("rpicam-vid") is not None:
        print(f"Using Raspberry Pi CSI camera {args.camera} via rpicam-vid ({args.fps} fps).")
        return RpiCamCapture(
            width=args.width,
            height=args.height,
            camera=args.camera,
            framerate=args.fps,
            shutter_us=args.shutter,
            gain=args.gain,
        )

    return None


def main() -> int:
    args = parse_args()

    try:
        detector = HandDetector(
            model_path=args.model,
            num_hands=args.max_hands,
            min_detection_confidence=args.min_confidence,
            auto_download=not args.no_download,
            infer_width=args.infer_width,
            enhance_contrast=args.enhance_contrast,
        )
    except Exception as exc:
        print(f"Error initializing hand detector: {exc}", file=sys.stderr)
        return 1

    face_detector = None
    if not args.no_face:
        try:
            face_detector = FaceDetector(
                model_path=args.face_model,
                num_faces=args.max_faces,
                auto_download=not args.no_download,
                infer_width=args.infer_width,
                enhance_contrast=args.enhance_contrast,
            )
        except Exception as exc:
            detector.close()
            print(f"Error initializing face detector: {exc}", file=sys.stderr)
            return 1

    cap = open_camera(args)
    if cap is None:
        if face_detector is not None:
            face_detector.close()
        detector.close()
        print(
            f"Error: Could not open webcam index {args.camera}. "
            "Check that a camera is connected and not used by another app.",
            file=sys.stderr,
        )
        return 1

    smoother = GestureSmoother(window_size=args.smooth_window)
    count_smoother = GestureSmoother(window_size=max(3, args.smooth_window))
    landmark_smoother = HandLandmarkSmoother()
    hand_id_tracker = HandIDTracker()
    tap_tracker = FingerTapTracker()
    face_metrics_tracker = FaceMetricsTracker(drowsy_seconds=args.drowsy_seconds)
    face_stride = max(1, args.face_stride)
    frame_index = 0
    last_face_results = []
    web_server = None
    if args.web:
        web_server = MJPEGStreamServer(port=args.web_port)
        web_server.start()
        print(f"Live web dashboard streaming at http://0.0.0.0:{args.web_port}/")
    gpio_timeout = None if args.gpio_timeout <= 0 else args.gpio_timeout
    try:
        gpio_ctrl = FingerGPIOController(
            pins=args.gpio_pins,
            mode=args.gpio_mode,
            active_low=args.active_low,
            hold_frames=args.gpio_hold,
            no_hand_timeout_s=gpio_timeout,
            dry_run=not args.gpio,
        )
    except Exception as exc:
        detector.close()
        cap.release()
        print(f"Error initializing GPIO controller: {exc}", file=sys.stderr)
        return 1
    show_debug = False
    show_face_labels = True
    window_name = "AI Hand & Face Tracker"
    start_time = time.monotonic()
    prev_frame_time = start_time
    fps = 0.0

    log_file = None
    csv_writer = None
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log_file = args.log.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        csv_writer.writerow([
            "timestamp_s",
            "hand_id",
            "handedness",
            "gesture",
            "movement_level",
            "peak_speed",
            "index_x",
            "index_y",
            "thumb_x",
            "thumb_y",
            "index_aperture",
            "total_taps",
            "tap_rate_hz",
            "last_tap_amp",
            "last_iti_ms",
            "just_tapped",
            "face_detected",
            "left_eye_ratio",
            "right_eye_ratio",
            "mouth_open_ratio",
            "blink_count",
            "drowsy",
            "yawning",
            "head_pose",
            "emotion",
            "emotion_conf",
        ])

    print(
        "Running AI hand & face tracker. "
        "Press 'q'/Esc to quit, 'f' joints, 'v' face labels, 'r' reset taps."
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: Failed to read frame from webcam; exiting.")
                break

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = now - prev_frame_time
            prev_frame_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            elapsed_s = now - start_time
            timestamp_ms = int(elapsed_s * 1000)
            frame_index += 1
            detections = detector.detect(frame, timestamp_ms)

            face_results = []
            if face_detector is not None:
                if frame_index == 1 or (frame_index - 1) % face_stride == 0:
                    last_face_results = face_detector.detect(frame, timestamp_ms)
                face_results = last_face_results
            primary_face = face_results[0] if face_results else None
            face_metrics = face_metrics_tracker.update(primary_face, elapsed_s)

            active_ids = hand_id_tracker.match(detections)
            hand_entries = []
            for hand_id, (raw_landmarks, handedness) in zip(active_ids, detections):
                landmarks = landmark_smoother.smooth(hand_id, raw_landmarks, elapsed_s)
                raw_gesture = classify_gesture(landmarks)
                smoothed_label = smoother.update(hand_id, raw_gesture.name)
                smoothed_count = count_smoother.update(hand_id, str(raw_gesture.finger_count))
                gesture = GestureResult(
                    name=raw_gesture.name,
                    fingers=raw_gesture.fingers,
                    palm_size=raw_gesture.palm_size,
                    finger_count=int(smoothed_count),
                )
                motion = tap_tracker.update(hand_id, landmarks, elapsed_s)
                hand_entries.append((handedness, gesture, smoothed_label, motion))
                if csv_writer is not None:
                    idx_m = motion.fingers["index"]
                    any_just_tapped = any(m.just_tapped for m in motion.fingers.values())
                    csv_writer.writerow([
                        f"{elapsed_s:.4f}",
                        hand_id,
                        handedness,
                        smoothed_label,
                        motion.movement_level,
                        f"{motion.peak_speed:.4f}",
                        f"{idx_m.tip_pos[0]:.5f}",
                        f"{idx_m.tip_pos[1]:.5f}",
                        f"{motion.thumb_pos[0]:.5f}",
                        f"{motion.thumb_pos[1]:.5f}",
                        f"{idx_m.aperture:.4f}",
                        motion.total_taps,
                        f"{motion.tap_rate_hz:.3f}",
                        f"{motion.last_tap_amp:.4f}",
                        f"{motion.last_iti_ms:.1f}",
                        int(any_just_tapped),
                        int(primary_face is not None),
                        f"{primary_face.left_eye_ratio:.4f}" if primary_face else "",
                        f"{primary_face.right_eye_ratio:.4f}" if primary_face else "",
                        f"{primary_face.mouth_open_ratio:.4f}" if primary_face else "",
                        face_metrics.blink_count,
                        int(face_metrics.drowsy),
                        int(face_metrics.yawning),
                        face_metrics.head_pose,
                        face_metrics.emotion,
                        f"{face_metrics.emotion_confidence:.3f}",
                    ])
                draw_hand_overlay(
                    frame_bgr=frame,
                    landmarks=landmarks,
                    handedness=handedness,
                    gesture=gesture,
                    smoothed_label=smoothed_label,
                    show_debug=show_debug,
                )
                draw_motion_overlay(frame_bgr=frame, motion=motion)

            smoother.prune(active_ids)
            count_smoother.prune(active_ids)
            landmark_smoother.prune(active_ids)
            tap_tracker.prune(active_ids)
            if hand_entries:
                _, primary_gesture, _, _ = hand_entries[0]
                gpio_ctrl.update(
                    primary_gesture.finger_count,
                    primary_gesture.fingers,
                    elapsed_s,
                )
            else:
                gpio_ctrl.update(None, None, elapsed_s)

            if face_detector is not None:
                for face_idx, face in enumerate(face_results):
                    draw_face_overlay(
                        frame_bgr=frame,
                        face=face,
                        part_connections=face_detector.part_connections,
                        face_index=face_idx,
                        show_labels=show_face_labels,
                        emotion=face_metrics.emotion if face_idx == 0 else None,
                    )

            dashboard = render_dashboard(
                frame_bgr=frame,
                fps=fps,
                hand_entries=hand_entries,
                show_debug=show_debug,
                gpio_states=gpio_ctrl.status_pairs(),
                face_results=face_results,
                face_enabled=face_detector is not None,
                face_metrics=face_metrics,
            )

            if web_server is not None:
                web_server.publish(dashboard)

            cv2.imshow(window_name, dashboard)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                break
            if key == ord("f"):
                show_debug = not show_debug
            if key == ord("v"):
                show_face_labels = not show_face_labels
            if key == ord("r"):
                tap_tracker.reset()
                face_metrics_tracker.reset()
    finally:
        if web_server is not None:
            web_server.close()
        gpio_ctrl.close()
        if log_file is not None:
            log_file.flush()
            log_file.close()
        if face_detector is not None:
            face_detector.close()
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
