"""MediaPipe Tasks HandLandmarker wrapper and OpenCV drawing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import urllib.request

import cv2
import numpy as np

from gestures import GestureResult, HandMotionResult, LandmarkLike

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# Standard 21-point hand skeleton connections (independent of legacy mp.solutions).
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm bridge
    (5, 9), (9, 13), (13, 17),
)

GESTURE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Open Palm": (72, 201, 176),
    "Fist": (112, 123, 255),
    "Thumbs Up": (82, 214, 129),
    "Thumbs Down": (94, 114, 235),
    "Peace": (255, 200, 87),
    "Pointing": (255, 160, 77),
    "OK": (118, 228, 247),
    "Unknown": (180, 180, 180),
}


def ensure_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
    auto_download: bool = True,
) -> Path:
    """Return the local path to hand_landmarker.task, downloading it if missing."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    if not auto_download:
        raise FileNotFoundError(
            f"MediaPipe model not found at {model_path}. "
            f"Download it from {model_url} or omit --no-download."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    print(f"Downloading MediaPipe hand landmarker model to {model_path} ...")
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        tmp_path.replace(model_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Failed to download hand_landmarker.task from {model_url}: {exc}\n"
            f"You can download it manually and place it at {model_path}."
        ) from exc

    print("Model download complete.")
    return model_path


class HandDetector:
    """Wrapper around MediaPipe Tasks HandLandmarker for live video frames."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        auto_download: bool = True,
        infer_width: int = 640,
        enhance_contrast: bool = False,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise ImportError(
                "MediaPipe is not installed. Run: pip install -r requirements.txt"
            ) from exc

        resolved_model = ensure_model(model_path=model_path, auto_download=auto_download)
        self._mp = mp
        self._infer_width = infer_width
        self._clahe = (
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if enhance_contrast
            else None
        )

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> List[Tuple[List[LandmarkLike], str]]:
        """Detect hands in a BGR frame and return (landmarks, handedness_label) pairs."""
        # MediaPipe VIDEO mode requires strictly increasing timestamps.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        infer_frame = frame_bgr
        h, w = frame_bgr.shape[:2]
        if self._infer_width > 0 and w > self._infer_width:
            new_h = max(1, int(round(h * (self._infer_width / w))))
            infer_frame = cv2.resize(
                frame_bgr, (self._infer_width, new_h), interpolation=cv2.INTER_AREA
            )

        if self._clahe is not None:
            gray = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2GRAY)
            eq = self._clahe.apply(gray)
            rgb_frame = cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)
        else:
            rgb_frame = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb_frame,
        )
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        detections: List[Tuple[List[LandmarkLike], str]] = []
        if not result.hand_landmarks:
            return detections

        for idx, landmarks in enumerate(result.hand_landmarks):
            handedness = "Hand"
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                handedness = category.category_name or category.display_name or "Hand"
            detections.append((landmarks, handedness))
        return detections

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


FINGER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "thumb": (118, 228, 247),
    "index": (82, 214, 129),
    "middle": (255, 200, 87),
    "ring": (255, 160, 77),
    "pinky": (210, 140, 255),
}

_CONNECTION_FINGER: Tuple[str, ...] = (
    "thumb", "thumb", "thumb", "thumb",
    "index", "index", "index", "index",
    "middle", "middle", "middle", "middle",
    "ring", "ring", "ring", "ring",
    "pinky", "pinky", "pinky", "pinky",
    "palm", "palm", "palm",
)

_JOINT_LABELS: Tuple[str, ...] = (
    "W",
    "T1", "T2", "T3", "T4",
    "I1", "I2", "I3", "I4",
    "M1", "M2", "M3", "M4",
    "R1", "R2", "R3", "R4",
    "P1", "P2", "P3", "P4",
)


def _joint_color(idx: int, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if 1 <= idx <= 4:
        return FINGER_COLORS["thumb"]
    if 5 <= idx <= 8:
        return FINGER_COLORS["index"]
    if 9 <= idx <= 12:
        return FINGER_COLORS["middle"]
    if 13 <= idx <= 16:
        return FINGER_COLORS["ring"]
    if 17 <= idx <= 20:
        return FINGER_COLORS["pinky"]
    return fallback


def draw_hand_overlay(
    frame_bgr: np.ndarray,
    landmarks: Sequence[LandmarkLike],
    handedness: str,
    gesture: GestureResult,
    smoothed_label: str,
    show_debug: bool = False,
) -> None:
    """Draw the 21-landmark 5-finger skeleton, bounding box, and gesture/count badge."""
    height, width = frame_bgr.shape[:2]
    color = GESTURE_COLORS.get(smoothed_label, (200, 200, 200))

    points = [
        (int(lm.x * width), int(lm.y * height))
        for lm in landmarks
    ]

    # Color-coded 5-finger skeleton lines
    for (start_idx, end_idx), part in zip(HAND_CONNECTIONS, _CONNECTION_FINGER):
        seg_color = FINGER_COLORS.get(part, color)
        cv2.line(frame_bgr, points[start_idx], points[end_idx], seg_color, 2, cv2.LINE_AA)

    # All 21 landmark joints
    fingertips = {4, 8, 12, 16, 20}
    for idx, pt in enumerate(points):
        radius = 6 if idx in fingertips else 4
        j_color = _joint_color(idx, color)
        cv2.circle(frame_bgr, pt, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, pt, radius, j_color, 2, cv2.LINE_AA)
        if show_debug:
            cv2.putText(
                frame_bgr,
                _JOINT_LABELS[idx],
                (pt[0] + 6, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                j_color,
                1,
                cv2.LINE_AA,
            )

    # Hand bounding box with slight padding
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    pad = 16
    x1 = max(0, min(xs) - pad)
    y1 = max(0, min(ys) - pad)
    x2 = min(width - 1, max(xs) + pad)
    y2 = min(height - 1, max(ys) + pad)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    # Label badge with gesture and finger count (0-5)
    label_text = f"{handedness}: {smoothed_label} ({gesture.finger_count}/5)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label_text, font, scale, thickness)

    badge_y1 = max(0, y1 - th - baseline - 12)
    badge_y2 = badge_y1 + th + baseline + 10
    badge_x2 = min(width - 1, x1 + tw + 16)
    cv2.rectangle(frame_bgr, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
    cv2.putText(
        frame_bgr,
        label_text,
        (x1 + 8, badge_y2 - baseline - 4),
        font,
        scale,
        (20, 20, 20),
        thickness,
        cv2.LINE_AA,
    )


def draw_motion_overlay(
    frame_bgr: np.ndarray,
    motion: HandMotionResult,
) -> None:
    """Draw 5-finger live motion trails, thumb-index aperture line, and tap rings."""
    height, width = frame_bgr.shape[:2]

    def to_px(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (
            max(0, min(width - 1, int(pt[0] * width))),
            max(0, min(height - 1, int(pt[1] * height))),
        )

    # 1. Motion trails for all 5 fingertips
    for name, pts in motion.trails.items():
        if len(pts) < 2:
            continue
        base_color = FINGER_COLORS.get(name, (180, 180, 180))
        for i in range(1, len(pts)):
            p1 = to_px(pts[i - 1])
            p2 = to_px(pts[i])
            thickness = 1 if i < len(pts) // 2 else 2
            cv2.line(frame_bgr, p1, p2, base_color, thickness, cv2.LINE_AA)

    # 2. Thumb-index pinch/aperture line & per-finger tap indicators
    thumb_px = to_px(motion.thumb_pos)
    index_metrics = motion.fingers["index"]
    index_px = to_px(index_metrics.tip_pos)

    if index_metrics.is_tapping:
        line_color = (80, 240, 120)
    elif motion.movement_level == "Subtle":
        line_color = (70, 200, 255)
    elif motion.movement_level == "Active":
        line_color = (110, 140, 255)
    else:
        line_color = (160, 160, 160)

    cv2.line(frame_bgr, thumb_px, index_px, line_color, 2, cv2.LINE_AA)

    for name, fmetrics in motion.fingers.items():
        if name == "thumb":
            continue
        f_px = to_px(fmetrics.tip_pos)
        if fmetrics.just_tapped:
            cv2.circle(frame_bgr, f_px, 16, (80, 255, 140), 3, cv2.LINE_AA)
        elif fmetrics.is_tapping:
            cv2.circle(frame_bgr, f_px, 11, (80, 230, 120), 2, cv2.LINE_AA)


def _draw_face_parts_card(
    canvas: np.ndarray,
    px: int,
    y: int,
    panel_w: int,
    card_h: int,
    face_results: Sequence[object],
    face_metrics: object | None = None,
) -> None:
    """Draw compact facial-part identification card inside the dashboard."""
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + card_h), (28, 32, 42), -1)
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + card_h), (55, 62, 76), 1)
    if not face_results:
        cv2.putText(
            canvas, "FACE PARTS  |  NO FACE DETECTED", (px + 22, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 175, 190), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, "Face the camera to identify eyes, nose, mouth...", (px + 22, y + 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.39, (125, 134, 150), 1, cv2.LINE_AA,
        )
        return

    face = face_results[0]
    header_text = f"FACE PARTS | {len(face.parts)} PARTS"
    header_col = (118, 228, 247)
    if face_metrics is not None and face_metrics.drowsy:
        header_text = f"ALERT: DROWSY ({face_metrics.closed_duration_s:.1f}s)"
        header_col = (90, 95, 255)
    elif face_metrics is not None and face_metrics.yawning:
        header_text = "FACE ALERT: YAWNING"
        header_col = (70, 200, 255)
    elif face_metrics is not None:
        pct = int(round(face_metrics.emotion_confidence * 100))
        header_text = f"FACE | {face_metrics.emotion.upper()} ({pct}%)"

    cv2.putText(
        canvas, header_text,
        (px + 22, y + 19),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, header_col, 1, cv2.LINE_AA,
    )
    if face_metrics is not None:
        sub_text = (
            f"Blk:{face_metrics.blink_count} Pose:{face_metrics.head_pose}({face_metrics.head_roll_deg:+.0f}d) "
            f"E:{face.left_eye_ratio:.2f}/{face.right_eye_ratio:.2f} M:{face.mouth_open_ratio:.2f}"
        )
    else:
        sub_text = (
            f"L-Eye:{face.left_eye_ratio:.2f}  R-Eye:{face.right_eye_ratio:.2f}  "
            f"Mouth:{face.mouth_open_ratio:.2f}"
        )
    cv2.putText(
        canvas,
        sub_text,
        (px + 22, y + 39),
        cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 226, 238), 1, cv2.LINE_AA,
    )

    part_items = [
        ("L Brow", "Left Eyebrow", (255, 200, 87)),
        ("R Brow", "Right Eyebrow", (255, 200, 87)),
        ("L Eye", "Left Eye", (82, 214, 129)),
        ("R Eye", "Right Eye", (82, 214, 129)),
        ("L Iris", "Left Iris", (118, 228, 247)),
        ("R Iris", "Right Iris", (118, 228, 247)),
        ("Nose", "Nose", (255, 160, 77)),
        ("Mouth", "Mouth", (112, 123, 255)),
        ("Oval", "Face Oval", (170, 185, 200)),
    ]
    pill_w = 112
    pill_h = 18
    cols = 3
    for idx, (label, key, col) in enumerate(part_items):
        r = idx // cols
        c = idx % cols
        bx = px + 22 + c * (pill_w + 8)
        by = y + 48 + r * (pill_h + 5)
        if by + pill_h > y + card_h - 4:
            break
        present = key in face.parts
        bg = col if present else (44, 48, 58)
        fg = (18, 20, 26) if present else (120, 128, 142)
        cv2.rectangle(canvas, (bx, by), (bx + pill_w, by + pill_h), bg, -1)
        if present:
            cx, cy = face.parts[key].center
            text = f"{label} {cx:.2f},{cy:.2f}"
        else:
            text = f"{label} --"
        cv2.putText(
            canvas, text, (bx + 4, by + 13),
            cv2.FONT_HERSHEY_SIMPLEX, 0.31, fg, 1, cv2.LINE_AA,
        )


def render_dashboard(
    frame_bgr: np.ndarray,
    fps: float,
    hand_entries: Sequence[Tuple[str, GestureResult, str, HandMotionResult]],
    show_debug: bool,
    gpio_states: Sequence[Tuple[int, bool]] | None = None,
    face_results: Sequence[object] | None = None,
    face_enabled: bool = False,
    face_metrics: object | None = None,
) -> np.ndarray:
    """Combine live camera feed with a right-side AI Hand & Face Tracking Dashboard."""
    cam_h, cam_w = frame_bgr.shape[:2]
    panel_w = 400
    panel_h = max(cam_h, 720)
    canvas = np.full((panel_h, cam_w + panel_w, 3), (18, 20, 26), dtype=np.uint8)
    canvas[:cam_h, :cam_w] = frame_bgr

    px = cam_w
    cv2.line(canvas, (px, 0), (px, panel_h), (55, 60, 72), 2)

    # Header
    face_count = len(face_results) if face_results else 0
    cv2.rectangle(canvas, (px, 0), (px + panel_w, 62), (28, 32, 42), -1)
    cv2.putText(
        canvas, "AI HAND & FACE DASHBOARD", (px + 14, 26),
        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (118, 228, 247), 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"FPS:{fps:4.1f} | H:{len(hand_entries)} F:{face_count} | [F]Jnt:{'ON' if show_debug else 'OFF'} [V]Face [R]Rst [Q]",
        (px + 14, 49),
        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 198, 210), 1, cv2.LINE_AA,
    )

    gpio_reserve = 56 if gpio_states else 0
    face_card_h = 118 if face_enabled else 0

    if not hand_entries:
        cv2.putText(
            canvas, "Show a hand to the camera...", (px + 20, 114),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 158, 172), 1, cv2.LINE_AA,
        )
        if face_enabled:
            _draw_face_parts_card(
                canvas, px, 146, panel_w, face_card_h, face_results or (), face_metrics
            )
        if gpio_states:
            gy = panel_h - 56
            cv2.rectangle(canvas, (px + 12, gy), (px + panel_w - 12, gy + 46), (28, 32, 42), -1)
            cv2.rectangle(canvas, (px + 12, gy), (px + panel_w - 12, gy + 46), (55, 62, 76), 1)
            cv2.putText(
                canvas, "RPI5 GPIO:", (px + 20, gy + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 175, 190), 1, cv2.LINE_AA,
            )
            gx = px + 108
            for pin, is_on in gpio_states:
                bg = (82, 214, 129) if is_on else (44, 48, 58)
                fg = (18, 20, 26) if is_on else (150, 158, 172)
                cv2.rectangle(canvas, (gx, gy + 10), (gx + 48, gy + 36), bg, -1)
                cv2.putText(
                    canvas, f"{pin}", (gx + 13, gy + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, fg, 1, cv2.LINE_AA,
                )
                gx += 54
        return canvas

    handedness, gesture, smoothed_label, motion = hand_entries[0]
    y = 72

    # 1. Gesture & Finger Count (0-5) card
    card_color = GESTURE_COLORS.get(smoothed_label, (200, 200, 200))
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + 88), (28, 32, 42), -1)
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + 88), (55, 62, 76), 1)
    cv2.putText(
        canvas, f"{handedness.upper()} HAND  |  GESTURE", (px + 22, y + 19),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 175, 190), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, smoothed_label, (px + 22, y + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 0.78, card_color, 2, cv2.LINE_AA,
    )
    # Big 0-5 Finger Counter on right side of card
    cv2.putText(
        canvas, f"{gesture.finger_count}", (px + panel_w - 72, y + 54),
        cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "/5", (px + panel_w - 40, y + 54),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 170, 185), 1, cv2.LINE_AA,
    )

    # 5 Finger Extended/Curled Pills (T I M R P)
    pill_x = px + 22
    pill_y = y + 62
    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        is_up = gesture.fingers.get(fname, False)
        fcol = FINGER_COLORS[fname]
        bg = fcol if is_up else (44, 48, 58)
        fg = (18, 20, 26) if is_up else (140, 148, 162)
        cv2.rectangle(canvas, (pill_x, pill_y), (pill_x + 62, pill_y + 18), bg, -1)
        cv2.putText(
            canvas, fname[:3].upper(), (pill_x + 14, pill_y + 13),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, fg, 1, cv2.LINE_AA,
        )
        pill_x += 70

    y += 98

    # 2. All 5 Fingers: Live Position, Joint Coordinates & Movement Table
    table_h = 240 if face_enabled else 264
    row_step = 40 if face_enabled else 44
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + table_h), (28, 32, 42), -1)
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + table_h), (55, 62, 76), 1)
    wx, wy = motion.wrist_pos
    cv2.putText(
        canvas, f"5-FINGER POSITIONS & MOVEMENT  (Wrist {wx:.2f},{wy:.2f})",
        (px + 22, y + 19),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 175, 190), 1, cv2.LINE_AA,
    )

    row_y = y + 38
    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        fm = motion.fingers[fname]
        fcol = FINGER_COLORS[fname]
        is_up = gesture.fingers.get(fname, False)
        tx, ty = fm.tip_pos
        bx, by = fm.joints[0]
        mx, my = fm.joints[1]

        # Finger dot & name
        cv2.circle(canvas, (px + 26, row_y - 4), 5, fcol if is_up else (75, 80, 92), -1)
        cv2.putText(
            canvas, fname.capitalize(), (px + 38, row_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 244, 250), 1, cv2.LINE_AA,
        )
        # Live Tip Position
        cv2.putText(
            canvas, f"Tip({tx:.2f},{ty:.2f})", (px + 105, row_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.41, fcol, 1, cv2.LINE_AA,
        )
        # Movement state + speed bar
        mv_col = (
            (110, 140, 255) if fm.movement_level == "Active"
            else ((70, 200, 255) if fm.movement_level == "Subtle" else (130, 138, 150))
        )
        cv2.putText(
            canvas, f"{fm.movement_level[:3]} {fm.speed:4.1f}", (px + 228, row_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.39, mv_col, 1, cv2.LINE_AA,
        )
        bar_x1, bar_y1 = px + 302, row_y - 9
        bar_w = 74
        fill_w = min(bar_w, int((fm.speed / 2.0) * bar_w))
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + 8), (45, 50, 62), -1)
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y1 + 8), mv_col, -1)

        # Second sub-line: Base & Mid joint coordinates
        cv2.putText(
            canvas,
            f"J1({bx:.2f},{by:.2f})  J2({mx:.2f},{my:.2f})",
            (px + 38, row_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 158, 172), 1, cv2.LINE_AA,
        )
        row_y += row_step

    y += table_h + 10

    # 3. Finger-Tapping & Live Aperture Waveform
    face_reserve = (face_card_h + 10) if face_enabled else 0
    tap_h = max(106, panel_h - y - 10 - gpio_reserve - face_reserve)
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + tap_h), (28, 32, 42), -1)
    cv2.rectangle(canvas, (px + 12, y), (px + panel_w - 12, y + tap_h), (55, 62, 76), 1)
    cv2.putText(
        canvas, "FINGER-TAPPING & APERTURE WAVEFORM", (px + 22, y + 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.39, (165, 175, 190), 1, cv2.LINE_AA,
    )

    tap_str = "  ".join(
        f"{k[0].upper()}:{motion.fingers[k].tap_count}"
        for k in ("index", "middle", "ring", "pinky")
    )
    cv2.putText(
        canvas, f"Taps [{tap_str}] Total:{motion.total_taps} | {motion.tap_rate_hz:.1f}Hz",
        (px + 22, y + 38),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (82, 214, 129), 1, cv2.LINE_AA,
    )

    # Sparkline box
    gx1, gy1 = px + 22, y + 48
    gx2, gy2 = px + panel_w - 22, y + tap_h - 8
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (18, 20, 26), -1)
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (55, 62, 76), 1)
    hist = motion.aperture_history
    if len(hist) >= 2:
        max_ap = max(1.2, max(hist))
        pts = []
        n = len(hist)
        gw = gx2 - gx1 - 4
        gh = gy2 - gy1 - 4
        for idx, val in enumerate(hist):
            sx = gx1 + 2 + int((idx / max(1, n - 1)) * gw)
            norm = min(1.0, max(0.0, val / max_ap))
            sy = gy2 - 2 - int(norm * gh)
            pts.append((sx, sy))
        cv2.polylines(
            canvas, [np.array(pts, dtype=np.int32)], False, (118, 228, 247), 2, cv2.LINE_AA
        )

    y += tap_h + 10

    # 4. Facial Parts Identification Card
    if face_enabled:
        _draw_face_parts_card(
            canvas, px, y, panel_w, face_card_h, face_results or (), face_metrics
        )
        y += face_card_h + 10

    if gpio_states:
        gy = panel_h - 56
        cv2.rectangle(canvas, (px + 12, gy), (px + panel_w - 12, gy + 46), (28, 32, 42), -1)
        cv2.rectangle(canvas, (px + 12, gy), (px + panel_w - 12, gy + 46), (55, 62, 76), 1)
        cv2.putText(
            canvas, "RPI5 GPIO:", (px + 20, gy + 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 175, 190), 1, cv2.LINE_AA,
        )
        gx = px + 108
        for pin, is_on in gpio_states:
            bg = (82, 214, 129) if is_on else (44, 48, 58)
            fg = (18, 20, 26) if is_on else (150, 158, 172)
            cv2.rectangle(canvas, (gx, gy + 10), (gx + 48, gy + 36), bg, -1)
            cv2.putText(
                canvas, f"{pin}", (gx + 13, gy + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, fg, 1, cv2.LINE_AA,
            )
            gx += 54

    return canvas
