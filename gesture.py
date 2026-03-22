from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def ema(prev: Optional[float], new: float, alpha: float) -> float:
    if prev is None:
        return float(new)
    return float(alpha * new + (1.0 - alpha) * prev)


def dist2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = float(a[0] - b[0])
    dy = float(a[1] - b[1])
    return math.sqrt(dx * dx + dy * dy)


@dataclass
class TargetStabilizer:
    stable: Optional[int] = None
    cand: Optional[int] = None
    cand_count: int = 0
    none_count: int = 0

    def update(self, raw: Optional[int], lock: Optional[int], stable_frames: int, none_grace_frames: int) -> Optional[int]:
        if lock is not None:
            self.stable = lock
            self.cand = None
            self.cand_count = 0
            self.none_count = 0
            return self.stable

        if raw is None:
            self.none_count += 1
            if self.none_count > none_grace_frames:
                self.stable = None
                self.cand = None
                self.cand_count = 0
            return self.stable

        self.none_count = 0

        if raw == self.stable:
            self.cand = None
            self.cand_count = 0
            return self.stable

        if self.cand != raw:
            self.cand = raw
            self.cand_count = 1
        else:
            self.cand_count += 1

        if self.cand_count >= stable_frames:
            self.stable = raw
            self.cand = None
            self.cand_count = 0

        return self.stable


class PressDetector:
    """
    Pinch-as-press state machine (generalized to N targets).
    """
    def __init__(
        self,
        num_targets: int,
        baseline_alpha: float,
        baseline_band_frac: float,
        press_frac: float,
        release_frac: float,
        pinch_closing_delta_th: float,
        dwell_frames_to_arm: int,
        pinch_stable_frames: int,
        fast_press_stable_frames: int,
        pad_cooldown_sec: float,
    ) -> None:
        self.num_targets = int(max(1, num_targets))

        self.baseline_alpha = float(baseline_alpha)
        self.baseline_band_frac = float(baseline_band_frac)
        self.press_frac = float(press_frac)
        self.release_frac = float(release_frac)
        self.pinch_closing_delta_th = float(pinch_closing_delta_th)

        self.dwell_frames_to_arm = int(dwell_frames_to_arm)
        self.pinch_stable_frames = int(pinch_stable_frames)
        self.fast_press_stable_frames = int(fast_press_stable_frames)
        self.pad_cooldown_sec = float(pad_cooldown_sec)

        self.state = "IDLE"  # IDLE, HOVER, ARMED, HELD
        self.hover: Optional[int] = None
        self.armed: Optional[int] = None
        self.held: Optional[int] = None

        self._dwell = 0
        self._press = 0
        self._release = 0

        self._last_trigger_ts = [-1e9] * self.num_targets
        self.open_baseline: Optional[float] = None
        self.ready_for_press: bool = True

    def hard_reset(self) -> None:
        self.state = "IDLE"
        self.hover = None
        self.armed = None
        self.held = None
        self._dwell = 0
        self._press = 0
        self._release = 0
        self._last_trigger_ts = [-1e9] * self.num_targets
        self.open_baseline = None
        self.ready_for_press = True

    def reset(self) -> None:
        self.state = "IDLE"
        self.hover = None
        self.armed = None
        self.held = None
        self._dwell = 0
        self._press = 0
        self._release = 0

    def _update_baseline(self, pinch_ratio: float) -> None:
        if self.open_baseline is None:
            self.open_baseline = float(pinch_ratio)
            return

        band_floor = float(self.open_baseline) * (1.0 - self.baseline_band_frac)
        if pinch_ratio >= band_floor:
            self.open_baseline = ema(self.open_baseline, float(pinch_ratio), self.baseline_alpha)

    def update(
        self,
        target: Optional[int],
        pinch_ratio: Optional[float],
        pinch_delta: Optional[float],
        speed_fast: bool,
        now: float,
    ) -> Optional[int]:
        if target is None or pinch_ratio is None:
            self.reset()
            return None
        if not (0 <= int(target) < self.num_targets):
            self.reset()
            return None

        target = int(target)
        pr = float(pinch_ratio)

        self._update_baseline(pr)
        if self.open_baseline is None:
            return None

        press_th = float(self.open_baseline) * (1.0 - self.press_frac)
        release_th = float(self.open_baseline) * (1.0 - self.release_frac)

        if self.hover != target:
            self.hover = target
            self._dwell = 1
        else:
            self._dwell += 1

        trigger: Optional[int] = None

        if self.state == "IDLE":
            self.state = "HOVER"

        if self.state == "HOVER":
            if self._dwell >= self.dwell_frames_to_arm:
                self.state = "ARMED"
                self.armed = target
                self.held = None
                self._press = 0
                self._release = 0
                self.ready_for_press = True

        if self.state == "ARMED":
            if self.armed != target:
                self.state = "HOVER"
                self.armed = None
                self._press = 0
                self._release = 0
                self.ready_for_press = True
            else:
                closing_fast = (
                    (not speed_fast)
                    and (pinch_delta is not None)
                    and (float(pinch_delta) >= self.pinch_closing_delta_th)
                )
                press_like = (pr < press_th) or (closing_fast and pr < release_th)

                required = self.fast_press_stable_frames if speed_fast else self.pinch_stable_frames

                if self.ready_for_press and press_like:
                    self._press += 1
                else:
                    self._press = 0

                if self._press >= required:
                    if now - self._last_trigger_ts[target] >= self.pad_cooldown_sec:
                        trigger = target
                        self._last_trigger_ts[target] = now

                    self.state = "HELD"
                    self.held = target
                    self._press = 0
                    self._release = 0
                    self.ready_for_press = False

        if self.state == "HELD":
            if pr > release_th:
                self._release += 1
            else:
                self._release = 0

            if self._release >= 1:
                self.state = "ARMED"
                self.armed = target
                self.held = None
                self._press = 0
                self._release = 0
                self.ready_for_press = True

        return trigger


# =========================
# Hand observation + assignment (2 hands -> 2 slots)
# =========================
@dataclass
class HandObs:
    wrist: Tuple[float, float]
    index_tip: Tuple[float, float]
    thumb_tip: Tuple[float, float]
    index_mcp: Tuple[float, float]
    handed_label: str


@dataclass
class HandSlot:
    slot_id: int
    color_bgr: Tuple[int, int, int]
    detector: PressDetector
    stab: TargetStabilizer

    last_wrist: Optional[Tuple[float, float]] = None
    x_s: Optional[float] = None
    y_s: Optional[float] = None

    pinch_s: Optional[float] = None
    pinch_raw_prev: Optional[float] = None

    tip_raw_prev: Optional[Tuple[float, float]] = None
    speed_s: Optional[float] = None

    miss_frames: int = 999
    handed_label: str = "-"


def assign_observations_to_slots(obs: List[HandObs], slots: List[HandSlot]) -> Dict[int, Optional[int]]:
    mapping: Dict[int, Optional[int]] = {i: None for i in range(len(slots))}
    if not obs:
        return mapping

    costs = []
    for s in slots:
        row = []
        for o in obs:
            row.append(1e6 if s.last_wrist is None else dist2(s.last_wrist, o.wrist))
        costs.append(row)

    if len(obs) == 1:
        best_slot = None
        best_cost = 1e18
        for si in range(len(slots)):
            c = costs[si][0]
            if slots[si].last_wrist is None and best_slot is None:
                best_slot = si
            if c < best_cost:
                best_cost = c
                best_slot = si
        mapping[int(best_slot)] = 0
        return mapping

    c00 = costs[0][0]; c01 = costs[0][1]
    c10 = costs[1][0]; c11 = costs[1][1]
    if (c00 + c11) <= (c01 + c10):
        mapping[0] = 0
        mapping[1] = 1
    else:
        mapping[0] = 1
        mapping[1] = 0
    return mapping
