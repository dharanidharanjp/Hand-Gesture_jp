"""Unit tests for the pure-geometry 21-landmark gesture classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gestures import (
    FingerTapTracker,
    GestureSmoother,
    HandIDTracker,
    HandLandmarkSmoother,
    INDEX_TIP,
    THUMB_TIP,
    classify_gesture,
)


@dataclass
class Point:
    x: float
    y: float
    z: float = 0.0


def _make_hand(
    thumb_pts,
    index_pts,
    middle_pts,
    ring_pts,
    pinky_pts,
    wrist=(0.50, 0.80),
):
    coords = [wrist, *thumb_pts, *index_pts, *middle_pts, *ring_pts, *pinky_pts]
    assert len(coords) == 21
    return [Point(x, y) for x, y in coords]


def _transform(hand, scale=1.0, dx=0.0, dy=0.0, mirror_x=False):
    out = []
    for p in hand:
        x = (1.0 - p.x) if mirror_x else p.x
        out.append(Point(x * scale + dx, p.y * scale + dy))
    return out


# Upright hand baseline coordinates (image y increases downward).
def _open_palm():
    return _make_hand(
        thumb_pts=[(0.43, 0.74), (0.37, 0.68), (0.31, 0.62), (0.25, 0.56)],
        index_pts=[(0.44, 0.60), (0.43, 0.49), (0.42, 0.40), (0.41, 0.32)],
        middle_pts=[(0.50, 0.58), (0.50, 0.46), (0.50, 0.37), (0.50, 0.28)],
        ring_pts=[(0.56, 0.60), (0.57, 0.49), (0.58, 0.40), (0.59, 0.32)],
        pinky_pts=[(0.62, 0.64), (0.64, 0.55), (0.66, 0.47), (0.68, 0.40)],
    )


def _fist():
    return _make_hand(
        thumb_pts=[(0.43, 0.73), (0.42, 0.66), (0.46, 0.62), (0.51, 0.62)],
        index_pts=[(0.44, 0.60), (0.44, 0.55), (0.45, 0.62), (0.46, 0.68)],
        middle_pts=[(0.50, 0.58), (0.50, 0.53), (0.50, 0.61), (0.50, 0.68)],
        ring_pts=[(0.56, 0.60), (0.56, 0.55), (0.55, 0.62), (0.54, 0.68)],
        pinky_pts=[(0.62, 0.64), (0.61, 0.60), (0.59, 0.66), (0.58, 0.71)],
    )


def _thumbs_up():
    # Hand rotated sideways with fingers curled to the right and thumb pointing straight up.
    return _make_hand(
        wrist=(0.35, 0.62),
        thumb_pts=[(0.40, 0.54), (0.42, 0.46), (0.42, 0.38), (0.42, 0.30)],
        index_pts=[(0.50, 0.54), (0.58, 0.54), (0.54, 0.58), (0.47, 0.58)],
        middle_pts=[(0.51, 0.61), (0.59, 0.61), (0.55, 0.65), (0.48, 0.65)],
        ring_pts=[(0.50, 0.68), (0.58, 0.68), (0.54, 0.72), (0.47, 0.72)],
        pinky_pts=[(0.48, 0.74), (0.55, 0.74), (0.52, 0.78), (0.46, 0.78)],
    )


def _thumbs_down():
    # Mirror thumbs-up vertically so the thumb points straight down.
    return [Point(p.x, 1.24 - p.y) for p in _thumbs_up()]


def _peace():
    return _make_hand(
        thumb_pts=[(0.43, 0.73), (0.44, 0.67), (0.49, 0.63), (0.54, 0.62)],
        index_pts=[(0.44, 0.60), (0.42, 0.49), (0.40, 0.40), (0.38, 0.31)],
        middle_pts=[(0.50, 0.58), (0.52, 0.46), (0.54, 0.37), (0.56, 0.28)],
        ring_pts=[(0.56, 0.60), (0.56, 0.55), (0.55, 0.63), (0.54, 0.69)],
        pinky_pts=[(0.62, 0.64), (0.61, 0.60), (0.59, 0.67), (0.58, 0.72)],
    )


def _pointing():
    return _make_hand(
        thumb_pts=[(0.43, 0.73), (0.44, 0.67), (0.49, 0.63), (0.53, 0.62)],
        index_pts=[(0.44, 0.60), (0.44, 0.49), (0.44, 0.40), (0.44, 0.31)],
        middle_pts=[(0.50, 0.58), (0.50, 0.53), (0.50, 0.61), (0.50, 0.68)],
        ring_pts=[(0.56, 0.60), (0.56, 0.55), (0.55, 0.62), (0.54, 0.68)],
        pinky_pts=[(0.62, 0.64), (0.61, 0.60), (0.59, 0.66), (0.58, 0.71)],
    )


def _ok():
    return _make_hand(
        thumb_pts=[(0.43, 0.73), (0.39, 0.65), (0.39, 0.56), (0.43, 0.49)],
        index_pts=[(0.44, 0.60), (0.42, 0.52), (0.43, 0.48), (0.44, 0.48)],
        middle_pts=[(0.50, 0.58), (0.51, 0.46), (0.52, 0.37), (0.53, 0.28)],
        ring_pts=[(0.56, 0.60), (0.58, 0.49), (0.60, 0.40), (0.62, 0.32)],
        pinky_pts=[(0.62, 0.64), (0.65, 0.55), (0.68, 0.47), (0.71, 0.40)],
    )


def _unknown():
    # Three fingers up (index, middle, ring) with pinky curled.
    return _make_hand(
        thumb_pts=[(0.43, 0.73), (0.44, 0.67), (0.49, 0.63), (0.53, 0.62)],
        index_pts=[(0.44, 0.60), (0.44, 0.49), (0.44, 0.40), (0.44, 0.31)],
        middle_pts=[(0.50, 0.58), (0.50, 0.46), (0.50, 0.37), (0.50, 0.28)],
        ring_pts=[(0.56, 0.60), (0.57, 0.49), (0.58, 0.40), (0.59, 0.32)],
        pinky_pts=[(0.62, 0.64), (0.61, 0.60), (0.59, 0.66), (0.58, 0.71)],
    )


class TestClassifyGesture(unittest.TestCase):
    def test_preset_gestures(self):
        cases = [
            ("Open Palm", _open_palm()),
            ("Fist", _fist()),
            ("Thumbs Up", _thumbs_up()),
            ("Thumbs Down", _thumbs_down()),
            ("Peace", _peace()),
            ("Pointing", _pointing()),
            ("OK", _ok()),
            ("Unknown", _unknown()),
        ]
        for expected, hand in cases:
            with self.subTest(gesture=expected):
                self.assertEqual(classify_gesture(hand).name, expected)

    def test_finger_counting(self):
        expected_counts = [
            (0, _fist()),
            (1, _pointing()),
            (2, _peace()),
            (3, _unknown()),
            (5, _open_palm()),
        ]
        for expected_count, hand in expected_counts:
            with self.subTest(count=expected_count):
                self.assertEqual(classify_gesture(hand).finger_count, expected_count)

    def test_mirrored_hands(self):
        cases = [
            ("Open Palm", _open_palm()),
            ("Fist", _fist()),
            ("Thumbs Up", _thumbs_up()),
            ("Thumbs Down", _thumbs_down()),
            ("Peace", _peace()),
            ("Pointing", _pointing()),
            ("OK", _ok()),
        ]
        for expected, hand in cases:
            mirrored = _transform(hand, mirror_x=True)
            with self.subTest(gesture=expected):
                self.assertEqual(classify_gesture(mirrored).name, expected)

    def test_scale_and_translation_invariance(self):
        for expected, hand in [("Open Palm", _open_palm()), ("Thumbs Up", _thumbs_up()), ("OK", _ok())]:
            scaled = _transform(hand, scale=0.45, dx=0.2, dy=0.1)
            with self.subTest(gesture=expected):
                self.assertEqual(classify_gesture(scaled).name, expected)

    def test_invalid_landmark_count_raises(self):
        with self.assertRaises(ValueError):
            classify_gesture([Point(0.0, 0.0)] * 10)

    def test_degenerate_hand_returns_unknown(self):
        self.assertEqual(classify_gesture([Point(0.5, 0.5)] * 21).name, "Unknown")


class TestGestureSmoother(unittest.TestCase):
    def test_majority_vote_filters_flicker(self):
        smoother = GestureSmoother(window_size=5)
        outputs = [
            smoother.update(0, label)
            for label in ["Peace", "Peace", "Peace", "Pointing", "Peace"]
        ]
        self.assertEqual(outputs[-1], "Peace")

    def test_prune_removes_inactive_hands(self):
        smoother = GestureSmoother(window_size=3)
        smoother.update(0, "Fist")
        smoother.update(1, "Open Palm")
        smoother.prune([1])
        self.assertEqual(smoother.update(0, "Peace"), "Peace")


class TestFingerTapTracker(unittest.TestCase):
    @staticmethod
    def _hand_with_index_gap(gap: float, shift_x: float = 0.0):
        hand = _open_palm()
        thumb_tip = hand[THUMB_TIP]
        hand[INDEX_TIP] = Point(thumb_tip.x + gap + shift_x, thumb_tip.y)
        return hand

    def test_tracks_live_position_and_movement_levels(self):
        tracker = FingerTapTracker(ema_alpha=1.0)
        base = _open_palm()
        res0 = tracker.update(0, base, timestamp_s=0.0)
        self.assertEqual(res0.movement_level, "Still")
        self.assertEqual(res0.fingers["index"].tip_pos, (base[INDEX_TIP].x, base[INDEX_TIP].y))

        # Subtle micro-displacement (~0.008 in normalized space -> ~0.36 p/s over 0.1s)
        subtle = _open_palm()
        subtle[INDEX_TIP] = Point(subtle[INDEX_TIP].x + 0.008, subtle[INDEX_TIP].y)
        res1 = tracker.update(0, subtle, timestamp_s=0.1)
        self.assertEqual(res1.movement_level, "Subtle")

        # Larger rapid displacement -> Active
        active = _open_palm()
        active[INDEX_TIP] = Point(active[INDEX_TIP].x + 0.08, active[INDEX_TIP].y)
        res2 = tracker.update(0, active, timestamp_s=0.2)
        self.assertEqual(res2.movement_level, "Active")

    def test_detects_subtle_finger_tapping_with_hysteresis_and_reset(self):
        tracker = FingerTapTracker(
            close_ratio=0.28,
            open_ratio=0.36,
            min_tap_interval_s=0.05,
            ema_alpha=1.0,
        )
        # Palm size for _open_palm() is hypot(0, 0.22) = 0.22.
        # Gap 0.09 -> aperture ~0.41 (open); Gap 0.04 -> aperture ~0.18 (tapped).
        sequence = [
            (0.00, 0.09, False, 0),
            (0.10, 0.04, True, 1),   # Tap 1
            (0.15, 0.07, False, 1),  # Inside hysteresis band (~0.32): stays closed, no double count
            (0.20, 0.09, False, 1),  # Re-opened
            (0.30, 0.04, True, 2),   # Tap 2
        ]
        for t, gap, expected_just_tapped, expected_total in sequence:
            res = tracker.update(0, self._hand_with_index_gap(gap), timestamp_s=t)
            self.assertEqual(res.fingers["index"].just_tapped, expected_just_tapped)
            self.assertEqual(res.total_taps, expected_total)

        self.assertGreater(res.tap_rate_hz, 0.0)
        self.assertGreater(res.last_tap_amp, 0.0)
        self.assertAlmostEqual(res.last_iti_ms, 200.0, places=3)
        self.assertEqual(len(res.aperture_history), len(sequence))
        tracker.reset(0)
        res_after = tracker.update(0, self._hand_with_index_gap(0.09), timestamp_s=0.4)
        self.assertEqual(res_after.total_taps, 0)
        self.assertEqual(res_after.last_iti_ms, 0.0)

    def test_detects_vertical_surface_micro_tap(self):
        tracker = FingerTapTracker(ema_alpha=1.0, min_tap_interval_s=0.05)
        rest = _open_palm()
        tracker.update(0, rest, timestamp_s=0.0)

        # Dip index fingertip downward by 0.04 (~0.18 palm units) without pinching thumb
        dip = _open_palm()
        dip[INDEX_TIP] = Point(dip[INDEX_TIP].x, dip[INDEX_TIP].y + 0.04)
        res_dip = tracker.update(0, dip, timestamp_s=0.1)
        self.assertTrue(res_dip.fingers["index"].just_tapped)
        self.assertEqual(res_dip.fingers["index"].tap_count, 1)

        # Rebound back up, then tap again
        tracker.update(0, rest, timestamp_s=0.2)
        res_dip2 = tracker.update(0, dip, timestamp_s=0.3)
        self.assertEqual(res_dip2.fingers["index"].tap_count, 2)
        self.assertAlmostEqual(res_dip2.last_iti_ms, 200.0, places=3)

    def test_tap_detection_is_scale_invariant(self):
        tracker = FingerTapTracker(ema_alpha=1.0)
        open_small = _transform(self._hand_with_index_gap(0.09), scale=0.4, dx=0.3, dy=0.2)
        tap_small = _transform(self._hand_with_index_gap(0.04), scale=0.4, dx=0.3, dy=0.2)

        tracker.update(0, open_small, timestamp_s=0.0)
        res = tracker.update(0, tap_small, timestamp_s=0.1)
        self.assertEqual(res.fingers["index"].tap_count, 1)
        self.assertTrue(res.fingers["index"].just_tapped)

    def test_tracks_all_five_fingers_and_joints(self):
        tracker = FingerTapTracker(ema_alpha=1.0)
        hand = _open_palm()
        res = tracker.update(0, hand, timestamp_s=0.0)
        self.assertEqual(
            tuple(res.fingers.keys()),
            ("thumb", "index", "middle", "ring", "pinky"),
        )
        for name, metrics in res.fingers.items():
            self.assertEqual(len(metrics.joints), 4, msg=f"{name} should have 4 joints")
            self.assertEqual(metrics.tip_pos, metrics.joints[-1])


class TestDetectionStabilizers(unittest.TestCase):
    def test_landmark_smoother_dampens_jitter(self):
        smoother = HandLandmarkSmoother(min_cutoff=1.0, beta=0.01)
        h0 = _open_palm()
        h1 = _open_palm()
        h1[INDEX_TIP] = Point(h1[INDEX_TIP].x + 0.02, h1[INDEX_TIP].y)
        smoother.smooth(0, h0, 0.0)
        out = smoother.smooth(0, h1, 0.033)
        self.assertGreater(out[INDEX_TIP].x, h0[INDEX_TIP].x)
        self.assertLess(out[INDEX_TIP].x, h1[INDEX_TIP].x)

    def test_hand_id_tracker_preserves_identity_on_reorder(self):
        tracker = HandIDTracker()
        left = _open_palm()
        right = _transform(_open_palm(), dx=0.35)
        id_l, id_r = tracker.match([(left, "Left"), (right, "Right")])
        # Swap list order next frame: IDs must stay attached to their hands.
        id_r2, id_l2 = tracker.match([(right, "Right"), (left, "Left")])
        self.assertEqual((id_l2, id_r2), (id_l, id_r))


if __name__ == "__main__":
    unittest.main()
