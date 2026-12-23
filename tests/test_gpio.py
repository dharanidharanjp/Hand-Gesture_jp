"""Unit tests for the Raspberry Pi 5 FingerGPIOController."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpio_io import FingerGPIOController


class TestFingerGPIOController(unittest.TestCase):
    def test_bar_mode_mapping(self):
        ctrl = FingerGPIOController(mode="bar", hold_frames=1, dry_run=True)
        self.assertEqual(ctrl.update(0, None, 0.0), (False, False, False, False, False))
        self.assertEqual(ctrl.update(3, None, 0.1), (True, True, True, False, False))
        self.assertEqual(ctrl.update(5, None, 0.2), (True, True, True, True, True))

    def test_onehot_mode_mapping(self):
        ctrl = FingerGPIOController(mode="onehot", hold_frames=1, dry_run=True)
        self.assertEqual(ctrl.update(0, None, 0.0), (False, False, False, False, False))
        self.assertEqual(ctrl.update(1, None, 0.1), (True, False, False, False, False))
        self.assertEqual(ctrl.update(4, None, 0.2), (False, False, False, True, False))

    def test_finger_mode_mapping(self):
        ctrl = FingerGPIOController(mode="finger", hold_frames=1, dry_run=True)
        fingers = {
            "thumb": True,
            "index": False,
            "middle": True,
            "ring": False,
            "pinky": True,
        }
        self.assertEqual(ctrl.update(3, fingers, 0.0), (True, False, True, False, True))

    def test_hold_frames_debounces_glitches(self):
        ctrl = FingerGPIOController(mode="bar", hold_frames=3, dry_run=True)
        self.assertEqual(ctrl.update(2, None, 0.0), (False, False, False, False, False))
        self.assertEqual(ctrl.update(2, None, 0.1), (False, False, False, False, False))
        # Third consecutive frame commits the state
        self.assertEqual(ctrl.update(2, None, 0.2), (True, True, False, False, False))

    def test_no_hand_timeout_turns_off_pins(self):
        ctrl = FingerGPIOController(
            mode="bar", hold_frames=1, no_hand_timeout_s=1.0, dry_run=True
        )
        ctrl.update(4, None, 0.0)
        self.assertEqual(ctrl.update(None, None, 0.5), (True, True, True, True, False))
        self.assertEqual(ctrl.update(None, None, 1.1), (False, False, False, False, False))
        ctrl.close()
        self.assertEqual(
            ctrl.status_pairs(),
            ((17, False), (27, False), (22, False), (23, False), (24, False)),
        )


if __name__ == "__main__":
    unittest.main()
