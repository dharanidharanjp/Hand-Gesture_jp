"""MediaPipe Tasks FaceLandmarker wrapper and facial-part identification."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from detector import ensure_model
from gestures import LandmarkLike

DEFAULT_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_FACE_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "face_landmarker.task"
)

FACE_PART_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Face Oval": (170, 185, 200),
    "Left Eyebrow": (255, 200, 87),
    "Right Eyebrow": (255, 200, 87),
    "Left Eye": (82, 214, 129),
    "Right Eye": (82, 214, 129),
    "Left Iris": (118, 228, 247),
    "Right Iris": (118, 228, 247),
    "Nose": (255, 160, 77),
    "Mouth": (112, 123, 255),
}

FACE_PART_SHORT_LABELS: Dict[str, str] = {
    "Left Eyebrow": "L Brow",
    "Right Eyebrow": "R Brow",
    "Left Eye": "L Eye",
    "Right Eye": "R Eye",
    "Nose": "Nose",
    "Mouth": "Mouth",
}


@dataclass(frozen=True)
class FacePartSummary:
    """Identified facial part with normalized center and bounding box."""

    name: str
    center: Tuple[float, float]
    bbox: Tuple[float, float, float, float]
    point_count: int


@dataclass(frozen=True)
class FaceDetectionResult:
    """Detected face with 478 landmarks, identified parts, ratios, and blendshapes."""

    landmarks: Sequence[LandmarkLike]
    bbox: Tuple[float, float, float, float]
    parts: Dict[str, FacePartSummary]
    left_eye_ratio: float
    right_eye_ratio: float
    mouth_open_ratio: float
    blendshapes: Dict[str, float] = field(default_factory=dict)


def _dist(a: LandmarkLike, b: LandmarkLike) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _summarize_indices(
    name: str,
    landmarks: Sequence[LandmarkLike],
    indices: Iterable[int],
) -> FacePartSummary | None:
    pts = [landmarks[i] for i in indices if 0 <= i < len(landmarks)]
    if not pts:
        return None
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return FacePartSummary(
        name=name,
        center=(sum(xs) / len(xs), sum(ys) / len(ys)),
        bbox=(min(xs), min(ys), max(xs), max(ys)),
        point_count=len(pts),
    )


def _compute_eye_mouth_ratios(
    landmarks: Sequence[LandmarkLike],
) -> Tuple[float, float, float]:
    """Return 6-point EAR (left_eye, right_eye) and mouth_open_ratio."""
    if len(landmarks) < 400:
        return (0.0, 0.0, 0.0)

    l_w = max(_dist(landmarks[33], landmarks[133]), 1e-6)
    l_v1 = _dist(landmarks[159], landmarks[145])
    l_v2 = _dist(landmarks[160], landmarks[144])
    l_h = (l_v1 + l_v2) / 2.0 if l_v2 > 1e-6 else l_v1

    r_w = max(_dist(landmarks[362], landmarks[263]), 1e-6)
    r_v1 = _dist(landmarks[386], landmarks[374])
    r_v2 = _dist(landmarks[385], landmarks[380])
    r_h = (r_v1 + r_v2) / 2.0 if r_v2 > 1e-6 else r_v1

    m_w = max(_dist(landmarks[61], landmarks[291]), 1e-6)
    m_h = _dist(landmarks[13], landmarks[14])

    return (l_h / l_w, r_h / r_w, m_h / m_w)


def summarize_face_parts(
    landmarks: Sequence[LandmarkLike],
    part_connections: Dict[str, Sequence[Tuple[int, int]]],
    blendshapes: Dict[str, float] | None = None,
) -> FaceDetectionResult:
    """Summarize all identified facial parts from a face's landmark list."""
    if not landmarks:
        raise ValueError("landmarks must not be empty")

    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    face_bbox = (min(xs), min(ys), max(xs), max(ys))

    parts: Dict[str, FacePartSummary] = {}
    for name, conns in part_connections.items():
        indices = {idx for pair in conns for idx in pair}
        summary = _summarize_indices(name, landmarks, indices)
        if summary is not None:
            parts[name] = summary

    l_eye, r_eye, mouth = _compute_eye_mouth_ratios(landmarks)
    return FaceDetectionResult(
        landmarks=landmarks,
        bbox=face_bbox,
        parts=parts,
        left_eye_ratio=l_eye,
        right_eye_ratio=r_eye,
        mouth_open_ratio=mouth,
        blendshapes=dict(blendshapes) if blendshapes else {},
    )


class FaceDetector:
    """Wrapper around MediaPipe Tasks FaceLandmarker for live facial part detection."""

    def __init__(
        self,
        model_path: Path = DEFAULT_FACE_MODEL_PATH,
        num_faces: int = 1,
        min_detection_confidence: float = 0.5,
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

        resolved_model = ensure_model(
            model_path=model_path,
            model_url=DEFAULT_FACE_MODEL_URL,
            auto_download=auto_download,
        )
        self._mp = mp
        self._infer_width = infer_width
        self._clahe = (
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if enhance_contrast
            else None
        )

        flc = vision.FaceLandmarksConnections
        self._part_connections: Dict[str, Tuple[Tuple[int, int], ...]] = {
            "Face Oval": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_FACE_OVAL),
            "Left Eyebrow": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_LEFT_EYEBROW),
            "Right Eyebrow": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_RIGHT_EYEBROW),
            "Left Eye": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_LEFT_EYE),
            "Right Eye": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_RIGHT_EYE),
            "Left Iris": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_LEFT_IRIS),
            "Right Iris": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_RIGHT_IRIS),
            "Nose": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_NOSE),
            "Mouth": tuple((c.start, c.end) for c in flc.FACE_LANDMARKS_LIPS),
        }

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    @property
    def part_connections(self) -> Dict[str, Tuple[Tuple[int, int], ...]]:
        return self._part_connections

    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> List[FaceDetectionResult]:
        """Detect faces and identify facial parts in a BGR frame."""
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
        if not result.face_landmarks:
            return []

        out: List[FaceDetectionResult] = []
        bs_list = getattr(result, "face_blendshapes", None) or []
        for idx, landmarks in enumerate(result.face_landmarks):
            blendshapes: Dict[str, float] = {}
            if idx < len(bs_list) and bs_list[idx]:
                for cat in bs_list[idx]:
                    name = getattr(cat, "category_name", "")
                    if name:
                        blendshapes[name] = float(getattr(cat, "score", 0.0))
            out.append(
                summarize_face_parts(landmarks, self._part_connections, blendshapes)
            )
        return out

    def close(self) -> None:
        self._landmarker.close()


def draw_face_overlay(
    frame_bgr: np.ndarray,
    face: FaceDetectionResult,
    part_connections: Dict[str, Sequence[Tuple[int, int]]],
    face_index: int = 0,
    show_labels: bool = True,
    emotion: str | None = None,
) -> None:
    """Draw color-coded facial part contours, bounding box, and part labels."""
    height, width = frame_bgr.shape[:2]
    landmarks = face.landmarks

    def to_px(x: float, y: float) -> Tuple[int, int]:
        return (
            max(0, min(width - 1, int(x * width))),
            max(0, min(height - 1, int(y * height))),
        )

    # 1. Draw each facial part's contours in its own color
    for part_name, conns in part_connections.items():
        color = FACE_PART_COLORS.get(part_name, (200, 200, 200))
        thickness = 1 if part_name == "Face Oval" else 2
        for start_idx, end_idx in conns:
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                p1 = to_px(landmarks[start_idx].x, landmarks[start_idx].y)
                p2 = to_px(landmarks[end_idx].x, landmarks[end_idx].y)
                cv2.line(frame_bgr, p1, p2, color, thickness, cv2.LINE_AA)

    # 2. Overall face bounding box
    fx1, fy1 = to_px(face.bbox[0], face.bbox[1])
    fx2, fy2 = to_px(face.bbox[2], face.bbox[3])
    pad = 12
    fx1 = max(0, fx1 - pad)
    fy1 = max(0, fy1 - pad)
    fx2 = min(width - 1, fx2 + pad)
    fy2 = min(height - 1, fy2 + pad)
    cv2.rectangle(frame_bgr, (fx1, fy1), (fx2, fy2), (170, 185, 200), 1, cv2.LINE_AA)

    badge = f"Face #{face_index + 1}" + (f" | {emotion}" if emotion else "")
    (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(
        frame_bgr,
        (fx1, max(0, fy1 - 22)),
        (min(width - 1, fx1 + tw + 12), fy1),
        (170, 185, 200),
        -1,
    )
    cv2.putText(
        frame_bgr, badge, (fx1 + 6, max(15, fy1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (18, 20, 26), 1, cv2.LINE_AA,
    )

    # 3. Part identification labels
    if show_labels:
        for part_name, short_label in FACE_PART_SHORT_LABELS.items():
            summary = face.parts.get(part_name)
            if summary is None:
                continue
            color = FACE_PART_COLORS.get(part_name, (220, 220, 220))
            cx, cy = to_px(summary.center[0], summary.center[1])
            cv2.circle(frame_bgr, (cx, cy), 3, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame_bgr,
                short_label,
                (cx + 5, cy - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )


@dataclass(frozen=True)
class FaceMetricsResult:
    """Temporal blink, drowsiness, yawn, emotion, and head-pose metrics for a face."""

    blink_count: int
    just_blinked: bool
    eyes_closed: bool
    drowsy: bool
    closed_duration_s: float
    yawning: bool
    head_pose: str
    head_roll_deg: float = 0.0
    emotion: str = "Neutral"
    emotion_confidence: float = 0.0


def classify_emotion(face: FaceDetectionResult) -> Tuple[str, float]:
    """Classify facial emotion using MediaPipe neural blendshapes (with geometric fallback)."""
    bs = face.blendshapes
    if bs:
        def b(name: str) -> float:
            return bs.get(name, 0.0)

        smile = 0.5 * (b("mouthSmileLeft") + b("mouthSmileRight"))
        frown = 0.5 * (b("mouthFrownLeft") + b("mouthFrownRight"))
        brow_up = b("browInnerUp")
        brow_down = 0.5 * (b("browDownLeft") + b("browDownRight"))
        eye_wide = 0.5 * (b("eyeWideLeft") + b("eyeWideRight"))
        jaw_open = b("jawOpen")
        sneer = 0.5 * (b("noseSneerLeft") + b("noseSneerRight"))
        upper_up = 0.5 * (b("mouthUpperUpLeft") + b("mouthUpperUpRight"))
        stretch = 0.5 * (b("mouthStretchLeft") + b("mouthStretchRight"))
        press = 0.5 * (b("mouthPressLeft") + b("mouthPressRight"))

        scores: Dict[str, float] = {
            "Happy": smile * 1.25 - 0.3 * frown,
            "Surprised": 0.45 * jaw_open + 0.35 * brow_up + 0.45 * eye_wide,
            "Fear": 0.40 * eye_wide + 0.40 * brow_up + 0.35 * stretch + 0.15 * jaw_open - 0.3 * smile,
            "Angry": 0.85 * brow_down + 0.35 * press + 0.25 * frown - 0.4 * smile - 0.25 * jaw_open,
            "Disgust": 0.85 * sneer + 0.45 * upper_up + 0.20 * brow_down - 0.3 * smile,
            "Sad": 0.75 * frown + 0.45 * brow_up - 0.5 * smile - 0.3 * jaw_open,
        }
        best_emotion, best_score = max(scores.items(), key=lambda kv: kv[1])
        if best_score >= 0.28:
            return (best_emotion, min(1.0, best_score))
        return ("Neutral", max(0.0, min(1.0, 1.0 - max(0.0, best_score))))

    # Geometric fallback when blendshapes are unavailable.
    if face.mouth_open_ratio >= 0.55:
        return ("Surprised", min(1.0, face.mouth_open_ratio))
    return ("Neutral", 0.5)


def estimate_head_pose(face: FaceDetectionResult) -> Tuple[str, float]:
    """Estimate coarse head direction and roll angle (degrees) from face parts."""
    l_eye = face.parts.get("Left Eye")
    r_eye = face.parts.get("Right Eye")
    nose = face.parts.get("Nose")
    mouth = face.parts.get("Mouth")
    if l_eye is None or r_eye is None or nose is None:
        return ("Center", 0.0)

    dx_eyes = r_eye.center[0] - l_eye.center[0]
    dy_eyes = r_eye.center[1] - l_eye.center[1]
    roll_deg = math.degrees(math.atan2(dy_eyes, max(abs(dx_eyes), 1e-6)))

    eye_mid_x = (l_eye.center[0] + r_eye.center[0]) / 2.0
    eye_mid_y = (l_eye.center[1] + r_eye.center[1]) / 2.0
    eye_span = max(abs(dx_eyes), 1e-6)

    dx = (nose.center[0] - eye_mid_x) / eye_span
    if dx < -0.18:
        return ("Left", roll_deg)
    if dx > 0.18:
        return ("Right", roll_deg)

    if len(face.landmarks) > 152:
        forehead_y = face.landmarks[10].y
        chin_y = face.landmarks[152].y
        v_span = max(chin_y - forehead_y, 1e-6)
        nose_rel = (nose.center[1] - forehead_y) / v_span
        if nose_rel < 0.42:
            return ("Up", roll_deg)
        if nose_rel > 0.68:
            return ("Down", roll_deg)

    if mouth is not None:
        face_vspan = max(abs(mouth.center[1] - eye_mid_y), 1e-6)
        dy_ratio = (nose.center[1] - eye_mid_y) / face_vspan
        if dy_ratio < 0.34:
            return ("Up", roll_deg)
        if dy_ratio > 0.68:
            return ("Down", roll_deg)

    return ("Center", roll_deg)


class FaceMetricsTracker:
    """Track blinks, calibrated drowsiness, yawns, smoothed emotions, and head pose."""

    def __init__(
        self,
        eye_close_ratio: float = 0.18,
        eye_open_ratio: float = 0.22,
        mouth_yawn_ratio: float = 0.45,
        drowsy_seconds: float = 1.5,
        emotion_window: int = 7,
        auto_calibrate: bool = True,
    ) -> None:
        if eye_open_ratio <= eye_close_ratio:
            raise ValueError("eye_open_ratio must be greater than eye_close_ratio")
        self.eye_close_ratio = eye_close_ratio
        self.eye_open_ratio = eye_open_ratio
        self.mouth_yawn_ratio = mouth_yawn_ratio
        self.drowsy_seconds = drowsy_seconds
        self.auto_calibrate = auto_calibrate

        self._eyes_closed = False
        self._closed_since_s: float | None = None
        self._blink_count = 0
        self._ear_samples: Deque[float] = deque(maxlen=45)
        self._baseline_ear: float | None = None
        self._emotion_history: Deque[str] = deque(maxlen=max(1, emotion_window))

    def _effective_ear_thresholds(self) -> Tuple[float, float]:
        if not self.auto_calibrate or self._baseline_ear is None:
            return (self.eye_close_ratio, self.eye_open_ratio)
        close_t = max(0.12, min(0.24, self._baseline_ear * 0.72))
        open_t = max(close_t + 0.03, min(0.30, self._baseline_ear * 0.85))
        return (close_t, open_t)

    def update(self, face: FaceDetectionResult | None, timestamp_s: float) -> FaceMetricsResult:
        """Update blink/drowsiness/yawn/emotion/pose state for the primary detected face."""
        if face is None:
            self._eyes_closed = False
            self._closed_since_s = None
            return FaceMetricsResult(
                blink_count=self._blink_count,
                just_blinked=False,
                eyes_closed=False,
                drowsy=False,
                closed_duration_s=0.0,
                yawning=False,
                head_pose="--",
                head_roll_deg=0.0,
                emotion="--",
                emotion_confidence=0.0,
            )

        avg_ear = (face.left_eye_ratio + face.right_eye_ratio) / 2.0
        # Collect open-eye baseline samples for per-user EAR calibration.
        if self.auto_calibrate and avg_ear >= self.eye_open_ratio and not self._eyes_closed:
            self._ear_samples.append(avg_ear)
            if len(self._ear_samples) >= 15:
                sorted_s = sorted(self._ear_samples)
                self._baseline_ear = sorted_s[len(sorted_s) * 2 // 3]

        close_t, open_t = self._effective_ear_thresholds()
        just_blinked = False

        if not self._eyes_closed:
            if avg_ear <= close_t:
                self._eyes_closed = True
                self._closed_since_s = timestamp_s
        else:
            if avg_ear >= open_t:
                self._eyes_closed = False
                self._closed_since_s = None
                self._blink_count += 1
                just_blinked = True

        closed_duration_s = (
            max(0.0, timestamp_s - self._closed_since_s)
            if self._eyes_closed and self._closed_since_s is not None
            else 0.0
        )
        drowsy = closed_duration_s >= self.drowsy_seconds
        yawning = face.mouth_open_ratio >= self.mouth_yawn_ratio
        head_pose, head_roll_deg = estimate_head_pose(face)

        raw_emotion, raw_conf = classify_emotion(face)
        self._emotion_history.append(raw_emotion)
        counts = Counter(self._emotion_history)
        best_count = max(counts.values())
        smoothed_emotion = raw_emotion
        for item in reversed(self._emotion_history):
            if counts[item] == best_count:
                smoothed_emotion = item
                break

        return FaceMetricsResult(
            blink_count=self._blink_count,
            just_blinked=just_blinked,
            eyes_closed=self._eyes_closed,
            drowsy=drowsy,
            closed_duration_s=closed_duration_s,
            yawning=yawning,
            head_pose=head_pose,
            head_roll_deg=head_roll_deg,
            emotion=smoothed_emotion,
            emotion_confidence=raw_conf,
        )

    def reset(self) -> None:
        self._eyes_closed = False
        self._closed_since_s = None
        self._blink_count = 0
        self._ear_samples.clear()
        self._baseline_ear = None
        self._emotion_history.clear()
