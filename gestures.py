"""Pure-geometry hand gesture classification from 21 MediaPipe landmarks.

Supports:
  - Open Palm
  - Fist
  - Thumbs Up
  - Thumbs Down
  - Peace
  - Pointing
  - OK

All distance thresholds are normalized by palm size (wrist to middle-finger MCP),
making detection scale-invariant and usable for both left and right hands.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from typing import Deque, Dict, Protocol, Sequence, Tuple


# Standard MediaPipe 21-landmark indices
WRIST = 0

THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

FINGER_LANDMARKS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}


class LandmarkLike(Protocol):
    """Any object exposing normalized x, y coordinates (and optional z)."""

    x: float
    y: float


@dataclass(frozen=True)
class GestureResult:
    """Result of classifying a single hand's 21 landmarks."""

    name: str
    fingers: Dict[str, bool]
    palm_size: float
    finger_count: int = 0


def _dist_2d(a: LandmarkLike, b: LandmarkLike) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _angle_deg(a: LandmarkLike, b: LandmarkLike, c: LandmarkLike) -> float:
    """Return the angle ABC in degrees in [0, 180]."""
    bax, bay = a.x - b.x, a.y - b.y
    bcx, bcy = c.x - b.x, c.y - b.y
    mag_ba = math.hypot(bax, bay)
    mag_bc = math.hypot(bcx, bcy)
    if mag_ba == 0.0 or mag_bc == 0.0:
        return 0.0
    cos_val = (bax * bcx + bay * bcy) / (mag_ba * mag_bc)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def _palm_size(landmarks: Sequence[LandmarkLike]) -> float:
    wrist_to_middle = _dist_2d(landmarks[WRIST], landmarks[MIDDLE_MCP])
    palm_width = _dist_2d(landmarks[INDEX_MCP], landmarks[PINKY_MCP])
    return max(wrist_to_middle, palm_width)


def _is_finger_extended(
    landmarks: Sequence[LandmarkLike],
    mcp_idx: int,
    pip_idx: int,
    dip_idx: int,
    tip_idx: int,
) -> bool:
    """Determine if a non-thumb finger is extended using distance ratio and PIP angle."""
    wrist = landmarks[WRIST]
    mcp = landmarks[mcp_idx]
    pip = landmarks[pip_idx]
    dip = landmarks[dip_idx]
    tip = landmarks[tip_idx]

    dist_tip = _dist_2d(wrist, tip)
    dist_pip = _dist_2d(wrist, pip)
    dist_dip = _dist_2d(wrist, dip)
    pip_angle = _angle_deg(mcp, pip, tip)

    # Extended fingers point away from the wrist and stay relatively straight.
    return (
        dist_tip > dist_pip * 1.12
        and dist_tip > dist_dip * 0.98
        and pip_angle >= 140.0
    )


def _is_thumb_extended(landmarks: Sequence[LandmarkLike], palm: float) -> bool:
    """Determine if the thumb is extended outward from the palm."""
    tip = landmarks[THUMB_TIP]
    ip = landmarks[THUMB_IP]
    mcp = landmarks[THUMB_MCP]
    cmc = landmarks[THUMB_CMC]
    pinky_mcp = landmarks[PINKY_MCP]
    index_mcp = landmarks[INDEX_MCP]

    # Measure separation from the pinky side and index knuckle.
    tip_to_pinky = _dist_2d(tip, pinky_mcp)
    ip_to_pinky = _dist_2d(ip, pinky_mcp)
    tip_to_index = _dist_2d(tip, index_mcp)
    thumb_angle = _angle_deg(cmc, mcp, tip)

    return (
        thumb_angle >= 130.0
        and tip_to_index > palm * 0.50
        and tip_to_pinky > ip_to_pinky * 1.05
    )


def _thumb_vertical_direction(landmarks: Sequence[LandmarkLike], palm: float) -> str | None:
    """Return 'up', 'down', or None for a clearly vertical, extended thumb.

    Note: In image coordinates, y increases downward (smaller y is higher on screen).
    """
    tip = landmarks[THUMB_TIP]
    ip = landmarks[THUMB_IP]
    mcp = landmarks[THUMB_MCP]
    cmc = landmarks[THUMB_CMC]
    index_mcp = landmarks[INDEX_MCP]
    middle_mcp = landmarks[MIDDLE_MCP]

    dx = tip.x - mcp.x
    dy = tip.y - mcp.y

    # Ensure the thumb is genuinely sticking out away from the curled fingers.
    extended_from_palm = (
        _dist_2d(tip, index_mcp) > palm * 0.50
        and _dist_2d(tip, middle_mcp) > palm * 0.65
        and _angle_deg(cmc, mcp, tip) >= 135.0
    )
    if not extended_from_palm:
        return None

    # Must be clearly vertical relative to its horizontal lean.
    if abs(dy) < palm * 0.28 or abs(dy) < abs(dx) * 1.2:
        return None

    # Confirm the tip is past the IP joint in the same vertical direction.
    if dy < 0 and tip.y < ip.y:
        return "up"
    if dy > 0 and tip.y > ip.y:
        return "down"
    return None


def classify_gesture(landmarks: Sequence[LandmarkLike]) -> GestureResult:
    """Classify a single hand's 21 normalized landmarks into a preset gesture."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    palm = _palm_size(landmarks)
    if palm < 1e-6:
        empty = {name: False for name in ("thumb", "index", "middle", "ring", "pinky")}
        return GestureResult(name="Unknown", fingers=empty, palm_size=palm)

    fingers = {
        name: _is_finger_extended(landmarks, mcp, pip, dip, tip)
        for name, (mcp, pip, dip, tip) in FINGER_LANDMARKS.items()
    }
    fingers["thumb"] = _is_thumb_extended(landmarks, palm)

    thumb = fingers["thumb"]
    index = fingers["index"]
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]

    # 1. OK: thumb tip touches/pinches index tip while middle, ring, pinky are extended.
    pinch_dist = _dist_2d(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm
    if pinch_dist < 0.45 and middle and ring and pinky:
        name = "OK"
    # 2. Open Palm: all five fingers extended.
    elif thumb and index and middle and ring and pinky:
        name = "Open Palm"
    # 3. Peace: index and middle extended; ring and pinky curled.
    elif index and middle and not ring and not pinky:
        name = "Peace"
    # 4. Pointing: index extended; middle, ring, and pinky curled.
    elif index and not middle and not ring and not pinky:
        name = "Pointing"
    # 5. All four non-thumb fingers curled -> Thumbs Up / Thumbs Down / Fist.
    elif not index and not middle and not ring and not pinky:
        direction = _thumb_vertical_direction(landmarks, palm)
        if direction == "up":
            name = "Thumbs Up"
        elif direction == "down":
            name = "Thumbs Down"
        else:
            name = "Fist"
    else:
        name = "Unknown"

    ordered_fingers = {
        "thumb": thumb,
        "index": index,
        "middle": middle,
        "ring": ring,
        "pinky": pinky,
    }
    finger_count = sum(1 for is_up in ordered_fingers.values() if is_up)
    return GestureResult(
        name=name,
        fingers=ordered_fingers,
        palm_size=palm,
        finger_count=finger_count,
    )


class GestureSmoother:
    """Majority-vote temporal smoother to reduce frame-to-frame label flicker."""

    def __init__(self, window_size: int = 7) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window_size = window_size
        self._history: Dict[int, Deque[str]] = {}

    def update(self, hand_id: int, label: str) -> str:
        """Record a new prediction for hand_id and return the smoothed label."""
        buf = self._history.get(hand_id)
        if buf is None:
            buf = deque(maxlen=self.window_size)
            self._history[hand_id] = buf
        buf.append(label)
        counts = Counter(buf)
        # Prefer the most frequent label; break ties in favor of the latest label.
        best_count = max(counts.values())
        for item in reversed(buf):
            if counts[item] == best_count:
                return item
        return label

    def prune(self, active_hand_ids: Sequence[int]) -> None:
        """Drop history for hands no longer present in the frame."""
        active = set(active_hand_ids)
        stale = [hand_id for hand_id in self._history if hand_id not in active]
        for hand_id in stale:
            del self._history[hand_id]


ALL_FINGER_LANDMARKS: Dict[str, Tuple[int, int, int, int]] = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    **FINGER_LANDMARKS,
}

TIP_INDICES: Dict[str, int] = {
    "index": INDEX_TIP,
    "middle": MIDDLE_TIP,
    "ring": RING_TIP,
    "pinky": PINKY_TIP,
}


def _classify_speed(speed: float) -> str:
    if speed >= 0.85:
        return "Active"
    if speed >= 0.15:
        return "Subtle"
    return "Still"


@dataclass(frozen=True)
class FingerTapMetrics:
    """Live position, joint coordinates, micro-velocity, and tap state for one finger."""

    finger: str
    tip_pos: Tuple[float, float]
    joints: Tuple[Tuple[float, float], ...]
    aperture: float
    speed: float
    movement_level: str
    is_tapping: bool
    just_tapped: bool
    tap_count: int


@dataclass(frozen=True)
class HandMotionResult:
    """All-finger live positions, subtle movement, and finger-tapping summary."""

    hand_id: int
    wrist_pos: Tuple[float, float]
    thumb_pos: Tuple[float, float]
    fingers: Dict[str, FingerTapMetrics]
    total_taps: int
    tap_rate_hz: float
    movement_level: str
    peak_speed: float
    last_tap_amp: float
    last_iti_ms: float
    aperture_history: Tuple[float, ...]
    trails: Dict[str, Tuple[Tuple[float, float], ...]]


@dataclass
class _FingerState:
    prev_pos: Tuple[float, float] | None = None
    aperture_ema: float | None = None
    aperture_peak: float = 0.0
    rel_y_baseline: float | None = None
    rel_y_ema: float | None = None
    speed_ema: float = 0.0
    is_pinch_tapping: bool = False
    is_surface_tapping: bool = False
    tap_count: int = 0
    last_tap_time: float = -1e9
    trail: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=16))


@dataclass
class _HandMotionState:
    fingers: Dict[str, _FingerState] = field(
        default_factory=lambda: {name: _FingerState() for name in ALL_FINGER_LANDMARKS}
    )
    prev_timestamp_s: float | None = None
    tap_timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=32))
    aperture_history: Deque[float] = field(default_factory=lambda: deque(maxlen=60))
    last_tap_amp: float = 0.0
    last_iti_ms: float = 0.0
    last_any_tap_time: float = -1e9


class FingerTapTracker:
    """Detect subtle finger-tapping events and track live 5-finger positions."""

    def __init__(
        self,
        close_ratio: float = 0.28,
        open_ratio: float = 0.36,
        surface_dip_ratio: float = 0.14,
        surface_release_ratio: float = 0.06,
        min_tap_interval_s: float = 0.08,
        ema_alpha: float = 0.55,
        trail_len: int = 16,
    ) -> None:
        if close_ratio <= 0 or open_ratio <= close_ratio:
            raise ValueError("open_ratio must be greater than close_ratio > 0")
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.surface_dip_ratio = surface_dip_ratio
        self.surface_release_ratio = surface_release_ratio
        self.min_tap_interval_s = min_tap_interval_s
        self.ema_alpha = ema_alpha
        self.trail_len = trail_len
        self._hands: Dict[int, _HandMotionState] = {}

    def _register_tap(
        self,
        state: _HandMotionState,
        fstate: _FingerState,
        timestamp_s: float,
        amplitude: float,
    ) -> bool:
        if timestamp_s - fstate.last_tap_time < self.min_tap_interval_s:
            return False
        fstate.tap_count += 1
        fstate.last_tap_time = timestamp_s
        if state.last_any_tap_time > -1e8:
            state.last_iti_ms = (timestamp_s - state.last_any_tap_time) * 1000.0
        state.last_any_tap_time = timestamp_s
        state.last_tap_amp = amplitude
        state.tap_timestamps.append(timestamp_s)
        return True

    def update(
        self,
        hand_id: int,
        landmarks: Sequence[LandmarkLike],
        timestamp_s: float,
    ) -> HandMotionResult:
        """Update live 5-finger joint positions, micro-velocities, and tap counts."""
        if len(landmarks) != 21:
            raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

        state = self._hands.get(hand_id)
        if state is None:
            state = _HandMotionState(
                fingers={
                    name: _FingerState(trail=deque(maxlen=self.trail_len))
                    for name in ALL_FINGER_LANDMARKS
                }
            )
            self._hands[hand_id] = state

        palm = max(_palm_size(landmarks), 1e-6)
        wrist = landmarks[WRIST]
        wrist_pos = (wrist.x, wrist.y)
        thumb = landmarks[THUMB_TIP]
        thumb_pos = (thumb.x, thumb.y)

        dt = (
            max(1e-3, timestamp_s - state.prev_timestamp_s)
            if state.prev_timestamp_s is not None
            else 0.0
        )
        state.prev_timestamp_s = timestamp_s

        finger_results: Dict[str, FingerTapMetrics] = {}
        peak_speed = 0.0

        for name, joint_indices in ALL_FINGER_LANDMARKS.items():
            joints = tuple((landmarks[idx].x, landmarks[idx].y) for idx in joint_indices)
            tip = landmarks[joint_indices[-1]]
            mcp = landmarks[joint_indices[0]]
            tip_pos = (tip.x, tip.y)

            fstate = state.fingers[name]
            fstate.trail.append(tip_pos)

            if fstate.prev_pos is not None and dt > 0.0:
                disp = math.hypot(tip_pos[0] - fstate.prev_pos[0], tip_pos[1] - fstate.prev_pos[1])
                inst_speed = (disp / palm) / dt
                fstate.speed_ema = (
                    self.ema_alpha * inst_speed
                    + (1.0 - self.ema_alpha) * fstate.speed_ema
                )
            fstate.prev_pos = tip_pos
            peak_speed = max(peak_speed, fstate.speed_ema)

            just_tapped = False
            if name == "thumb":
                aperture = 0.0
            else:
                raw_aperture = _dist_2d(thumb, tip) / palm
                if fstate.aperture_ema is None:
                    fstate.aperture_ema = raw_aperture
                    fstate.aperture_peak = raw_aperture
                else:
                    fstate.aperture_ema = (
                        self.ema_alpha * raw_aperture
                        + (1.0 - self.ema_alpha) * fstate.aperture_ema
                    )
                    fstate.aperture_peak = max(fstate.aperture_peak, fstate.aperture_ema)
                aperture = fstate.aperture_ema

                if name == "index":
                    state.aperture_history.append(aperture)

                raw_rel_y = (tip.y - mcp.y) / palm
                if fstate.rel_y_ema is None:
                    fstate.rel_y_ema = raw_rel_y
                    fstate.rel_y_baseline = raw_rel_y
                else:
                    fstate.rel_y_ema = (
                        self.ema_alpha * raw_rel_y
                        + (1.0 - self.ema_alpha) * fstate.rel_y_ema
                    )
                    if not fstate.is_surface_tapping:
                        base_alpha = 0.08 if fstate.rel_y_ema > fstate.rel_y_baseline else 0.25
                        fstate.rel_y_baseline = (
                            base_alpha * fstate.rel_y_ema
                            + (1.0 - base_alpha) * fstate.rel_y_baseline
                        )

                if not fstate.is_pinch_tapping:
                    if aperture <= self.close_ratio:
                        fstate.is_pinch_tapping = True
                        amp = max(0.0, fstate.aperture_peak - aperture)
                        just_tapped = self._register_tap(state, fstate, timestamp_s, amp)
                        fstate.aperture_peak = aperture
                elif aperture >= self.open_ratio:
                    fstate.is_pinch_tapping = False

                dip = fstate.rel_y_ema - (fstate.rel_y_baseline or fstate.rel_y_ema)
                if not fstate.is_surface_tapping and not fstate.is_pinch_tapping:
                    if dip >= self.surface_dip_ratio:
                        fstate.is_surface_tapping = True
                        if not just_tapped:
                            just_tapped = self._register_tap(state, fstate, timestamp_s, dip)
                elif fstate.is_surface_tapping and dip <= self.surface_release_ratio:
                    fstate.is_surface_tapping = False

            finger_results[name] = FingerTapMetrics(
                finger=name,
                tip_pos=tip_pos,
                joints=joints,
                aperture=aperture,
                speed=fstate.speed_ema,
                movement_level=_classify_speed(fstate.speed_ema),
                is_tapping=fstate.is_pinch_tapping or fstate.is_surface_tapping,
                just_tapped=just_tapped,
                tap_count=fstate.tap_count,
            )

        while state.tap_timestamps and timestamp_s - state.tap_timestamps[0] > 3.0:
            state.tap_timestamps.popleft()
        tap_rate_hz = len(state.tap_timestamps) / 3.0

        total_taps = sum(m.tap_count for m in finger_results.values())
        return HandMotionResult(
            hand_id=hand_id,
            wrist_pos=wrist_pos,
            thumb_pos=thumb_pos,
            fingers=finger_results,
            total_taps=total_taps,
            tap_rate_hz=tap_rate_hz,
            movement_level=_classify_speed(peak_speed),
            peak_speed=peak_speed,
            last_tap_amp=state.last_tap_amp,
            last_iti_ms=state.last_iti_ms,
            aperture_history=tuple(state.aperture_history),
            trails={name: tuple(state.fingers[name].trail) for name in ALL_FINGER_LANDMARKS},
        )

    def reset(self, hand_id: int | None = None) -> None:
        """Reset tap counters and motion trails for one or all hands."""
        targets = self._hands.keys() if hand_id is None else ([hand_id] if hand_id in self._hands else [])
        for hid in targets:
            hstate = self._hands[hid]
            for fstate in hstate.fingers.values():
                fstate.tap_count = 0
                fstate.is_pinch_tapping = False
                fstate.is_surface_tapping = False
            hstate.tap_timestamps.clear()
            hstate.last_tap_amp = 0.0
            hstate.last_iti_ms = 0.0
            hstate.last_any_tap_time = -1e9

    def prune(self, active_hand_ids: Sequence[int]) -> None:
        """Drop tracking state for hands no longer present in the frame."""
        active = set(active_hand_ids)
        stale = [hand_id for hand_id in self._hands if hand_id not in active]
        for hand_id in stale:
            del self._hands[hand_id]


@dataclass
class _SmoothPoint:
    x: float
    y: float
    z: float = 0.0


class _OneEuroScalar:
    """One-Euro adaptive low-pass filter: smooth when still, responsive when fast."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            self._dx_prev = 0.0
            return x
        dt = max(1e-3, t - self._t_prev)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class HandLandmarkSmoother:
    """Per-hand One-Euro Filter for all 21 (x, y, z) landmarks."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self._filters: Dict[int, list[tuple[_OneEuroScalar, _OneEuroScalar, _OneEuroScalar]]] = {}

    def smooth(
        self, hand_id: int, landmarks: Sequence[LandmarkLike], timestamp_s: float
    ) -> list[_SmoothPoint]:
        if len(landmarks) != 21:
            raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")
        per_hand = self._filters.get(hand_id)
        if per_hand is None:
            per_hand = [
                (
                    _OneEuroScalar(self.min_cutoff, self.beta),
                    _OneEuroScalar(self.min_cutoff, self.beta),
                    _OneEuroScalar(self.min_cutoff, self.beta),
                )
                for _ in range(21)
            ]
            self._filters[hand_id] = per_hand

        out: list[_SmoothPoint] = []
        for lm, (fx, fy, fz) in zip(landmarks, per_hand):
            z = float(getattr(lm, "z", 0.0))
            out.append(
                _SmoothPoint(
                    x=fx.filter(float(lm.x), timestamp_s),
                    y=fy.filter(float(lm.y), timestamp_s),
                    z=fz.filter(z, timestamp_s),
                )
            )
        return out

    def prune(self, active_hand_ids: Sequence[int]) -> None:
        active = set(active_hand_ids)
        stale = [hid for hid in self._filters if hid not in active]
        for hid in stale:
            del self._filters[hid]


class HandIDTracker:
    """Assign stable integer IDs to detected hands using handedness and wrist proximity."""

    def __init__(self, max_match_dist: float = 0.25) -> None:
        self.max_match_dist = max_match_dist
        self._next_id = 0
        self._active: Dict[int, Tuple[str, float, float]] = {}

    def match(
        self, detections: Sequence[Tuple[Sequence[LandmarkLike], str]]
    ) -> list[int]:
        assigned: list[int] = []
        used_ids: set[int] = set()
        new_active: Dict[int, Tuple[str, float, float]] = {}

        for landmarks, handedness in detections:
            wx, wy = float(landmarks[WRIST].x), float(landmarks[WRIST].y)
            best_id: int | None = None
            best_score = float("inf")
            for hid, (prev_hand, px, py) in self._active.items():
                if hid in used_ids:
                    continue
                dist = math.hypot(wx - px, wy - py)
                penalty = 0.0 if prev_hand == handedness else 0.12
                score = dist + penalty
                if dist <= self.max_match_dist and score < best_score:
                    best_score = score
                    best_id = hid

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            used_ids.add(best_id)
            new_active[best_id] = (handedness, wx, wy)
            assigned.append(best_id)

        self._active = new_active
        return assigned
