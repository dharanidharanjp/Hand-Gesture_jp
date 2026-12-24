"""Unit tests for face detection part summarization and eye/mouth ratios."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_detector import FaceMetricsTracker, classify_emotion, summarize_face_parts


@dataclass
class Point:
    x: float
    y: float
    z: float = 0.0


def _make_synthetic_face(mouth_gap: float = 0.02, eye_gap: float = 0.015):
    pts = [Point(0.5, 0.5) for _ in range(478)]
    # Left eye horizontal corners (33, 133) and vertical lids (159/145, 160/144)
    pts[33] = Point(0.35, 0.40)
    pts[133] = Point(0.45, 0.40)
    pts[159] = Point(0.40, 0.40 - eye_gap / 2.0)
    pts[145] = Point(0.40, 0.40 + eye_gap / 2.0)
    pts[160] = Point(0.38, 0.40 - eye_gap / 2.0)
    pts[144] = Point(0.38, 0.40 + eye_gap / 2.0)
    # Right eye horizontal corners (362, 263) and vertical lids (386/374, 385/380)
    pts[362] = Point(0.55, 0.40)
    pts[263] = Point(0.65, 0.40)
    pts[386] = Point(0.60, 0.40 - eye_gap / 2.0)
    pts[374] = Point(0.60, 0.40 + eye_gap / 2.0)
    pts[385] = Point(0.58, 0.40 - eye_gap / 2.0)
    pts[380] = Point(0.58, 0.40 + eye_gap / 2.0)
    # Forehead & chin for pitch estimate
    pts[10] = Point(0.50, 0.25)
    pts[152] = Point(0.50, 0.80)
    # Mouth corners (61, 291) and inner lips (13, 14)
    pts[61] = Point(0.42, 0.65)
    pts[291] = Point(0.58, 0.65)
    pts[13] = Point(0.50, 0.65 - mouth_gap / 2.0)
    pts[14] = Point(0.50, 0.65 + mouth_gap / 2.0)
    # Nose tip/bridge
    pts[1] = Point(0.50, 0.52)
    pts[4] = Point(0.50, 0.56)
    return pts


class TestFaceDetector(unittest.TestCase):
    def test_summarize_face_parts_identifies_parts_and_ratios(self):
        landmarks = _make_synthetic_face(mouth_gap=0.04, eye_gap=0.02)
        conns = {
            "Left Eye": ((33, 133), (159, 145)),
            "Right Eye": ((362, 263), (386, 374)),
            "Nose": ((1, 4),),
            "Mouth": ((61, 291), (13, 14)),
        }
        result = summarize_face_parts(landmarks, conns)
        self.assertEqual(set(result.parts.keys()), set(conns.keys()))
        self.assertAlmostEqual(result.parts["Left Eye"].center[0], 0.40, places=3)
        self.assertAlmostEqual(result.parts["Nose"].center[1], 0.54, places=3)
        self.assertAlmostEqual(result.left_eye_ratio, 0.20, places=3)
        self.assertAlmostEqual(result.right_eye_ratio, 0.20, places=3)
        self.assertAlmostEqual(result.mouth_open_ratio, 0.25, places=3)

    def test_empty_landmarks_raises(self):
        with self.assertRaises(ValueError):
            summarize_face_parts([], {})

    def test_blink_drowsy_yawn_and_head_pose(self):
        conns = {
            "Left Eye": ((33, 133), (159, 145)),
            "Right Eye": ((362, 263), (386, 374)),
            "Nose": ((1, 4),),
            "Mouth": ((61, 291), (13, 14)),
        }
        tracker = FaceMetricsTracker(
            eye_close_ratio=0.18,
            eye_open_ratio=0.22,
            mouth_yawn_ratio=0.45,
            drowsy_seconds=1.0,
        )
        open_face = summarize_face_parts(_make_synthetic_face(mouth_gap=0.02, eye_gap=0.03), conns)
        closed_face = summarize_face_parts(_make_synthetic_face(mouth_gap=0.09, eye_gap=0.01), conns)

        r0 = tracker.update(open_face, 0.0)
        self.assertEqual(r0.head_pose, "Center")
        self.assertFalse(r0.yawning)
        self.assertEqual(r0.blink_count, 0)

        r1 = tracker.update(closed_face, 0.2)
        self.assertTrue(r1.eyes_closed)
        self.assertTrue(r1.yawning)
        self.assertFalse(r1.drowsy)

        r2 = tracker.update(closed_face, 1.3)
        self.assertTrue(r2.drowsy)

        r3 = tracker.update(open_face, 1.5)
        self.assertTrue(r3.just_blinked)
        self.assertEqual(r3.blink_count, 1)
        self.assertFalse(r3.drowsy)

    def test_classify_emotion_from_blendshapes(self):
        landmarks = _make_synthetic_face()
        conns = {"Left Eye": ((33, 133),), "Right Eye": ((362, 263),), "Nose": ((1, 4),)}

        happy = summarize_face_parts(
            landmarks, conns, {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}
        )
        self.assertEqual(classify_emotion(happy)[0], "Happy")

        surprised = summarize_face_parts(
            landmarks, conns, {"jawOpen": 0.7, "browInnerUp": 0.7, "eyeWideLeft": 0.6, "eyeWideRight": 0.6}
        )
        self.assertEqual(classify_emotion(surprised)[0], "Surprised")

        angry = summarize_face_parts(
            landmarks, conns, {"browDownLeft": 0.8, "browDownRight": 0.8, "mouthPressLeft": 0.5, "mouthPressRight": 0.5}
        )
        self.assertEqual(classify_emotion(angry)[0], "Angry")

        neutral = summarize_face_parts(landmarks, conns, {"mouthSmileLeft": 0.05})
        self.assertEqual(classify_emotion(neutral)[0], "Neutral")


if __name__ == "__main__":
    unittest.main()
