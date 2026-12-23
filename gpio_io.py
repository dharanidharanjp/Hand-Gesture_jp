"""Raspberry Pi 5 GPIO controller driven by finger count (0-5) or per-finger state."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Mapping, Sequence, Tuple

DEFAULT_GPIO_PINS: Tuple[int, int, int, int, int] = (17, 27, 22, 23, 24)
FINGER_ORDER: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
GPIO_MODES: Tuple[str, ...] = ("bar", "finger", "onehot")


def _import_gpiozero():
    """Import gpiozero, falling back to system dist-packages inside isolated venvs."""
    try:
        import gpiozero
        return gpiozero
    except ImportError:
        sys_dist = "/usr/lib/python3/dist-packages"
        if Path(sys_dist).is_dir() and sys_dist not in sys.path:
            sys.path.append(sys_dist)
        import gpiozero
        return gpiozero


class FingerGPIOController:
    """Map 0-5 finger count or individual finger states to 5 Raspberry Pi GPIO pins."""

    def __init__(
        self,
        pins: Sequence[int] = DEFAULT_GPIO_PINS,
        mode: str = "bar",
        active_low: bool = False,
        hold_frames: int = 4,
        no_hand_timeout_s: float | None = 1.5,
        dry_run: bool = False,
    ) -> None:
        if len(pins) != 5:
            raise ValueError(f"Expected 5 BCM GPIO pins, got {len(pins)}")
        if mode not in GPIO_MODES:
            raise ValueError(f"Unsupported GPIO mode {mode!r}; choose from {GPIO_MODES}")
        if hold_frames < 1:
            raise ValueError("hold_frames must be at least 1")

        self.pins: Tuple[int, ...] = tuple(int(p) for p in pins)
        self.mode = mode
        self.active_low = active_low
        self.hold_frames = hold_frames
        self.no_hand_timeout_s = no_hand_timeout_s
        self.dry_run = dry_run

        self._devices: List[object] = []
        if not dry_run:
            gpiozero = _import_gpiozero()
            for pin in self.pins:
                self._devices.append(
                    gpiozero.OutputDevice(
                        pin,
                        active_high=not active_low,
                        initial_value=False,
                    )
                )

        self._current_states: Tuple[bool, ...] = (False, False, False, False, False)
        self._pending_states: Tuple[bool, ...] | None = None
        self._pending_count = 0
        self._last_hand_time: float | None = None

    def compute_pin_states(
        self,
        finger_count: int,
        fingers: Mapping[str, bool] | None = None,
    ) -> Tuple[bool, ...]:
        """Compute desired boolean output states for the 5 configured pins."""
        count = max(0, min(5, int(finger_count)))
        if self.mode == "bar":
            return tuple(i < count for i in range(5))
        if self.mode == "onehot":
            if count == 0:
                return (False, False, False, False, False)
            return tuple(i == (count - 1) for i in range(5))
        # mode == "finger"
        if fingers is None:
            return tuple(i < count for i in range(5))
        return tuple(bool(fingers.get(name, False)) for name in FINGER_ORDER)

    def _apply_states(self, target: Tuple[bool, ...]) -> None:
        if target == self._current_states:
            return
        self._current_states = target
        for dev, is_on in zip(self._devices, target):
            if is_on:
                dev.on()
            else:
                dev.off()

    def update(
        self,
        finger_count: int | None,
        fingers: Mapping[str, bool] | None,
        timestamp_s: float,
    ) -> Tuple[bool, ...]:
        """Update GPIO outputs with frame-hold debouncing and optional no-hand timeout."""
        if finger_count is None:
            self._pending_states = None
            self._pending_count = 0
            if (
                self.no_hand_timeout_s is not None
                and self._last_hand_time is not None
                and (timestamp_s - self._last_hand_time) >= self.no_hand_timeout_s
            ):
                self._apply_states((False, False, False, False, False))
            return self._current_states

        self._last_hand_time = timestamp_s
        desired = self.compute_pin_states(finger_count, fingers)

        if desired == self._current_states:
            self._pending_states = None
            self._pending_count = 0
            return self._current_states

        if desired == self._pending_states:
            self._pending_count += 1
        else:
            self._pending_states = desired
            self._pending_count = 1

        if self._pending_count >= self.hold_frames:
            self._apply_states(desired)
            self._pending_states = None
            self._pending_count = 0

        return self._current_states

    def status_pairs(self) -> Tuple[Tuple[int, bool], ...]:
        """Return ((bcm_pin, is_on), ...) for dashboard display."""
        return tuple(zip(self.pins, self._current_states))

    def close(self) -> None:
        """Turn all pins OFF and release GPIO devices."""
        self._apply_states((False, False, False, False, False))
        for dev in self._devices:
            dev.close()
        self._devices.clear()
