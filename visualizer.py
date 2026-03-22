from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    def contains(self, x: int, y: int) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

# =========================
# Waveforms (Sampler)
# =========================
class WaveformBank:
    """
    Precompute small waveforms for each sample for fast drawing.
    Each waveform is a float array in [-1, 1] of length `points`.
    """
    def __init__(self, samples: List[np.ndarray], points: int = 96) -> None:
        self.points = int(points)
        self.waves: List[np.ndarray] = []
        for s in samples:
            self.waves.append(self._make_wave(s))

    def _make_wave(self, buf: np.ndarray) -> np.ndarray:
        if buf.ndim != 2 or buf.shape[0] < 2:
            return np.zeros((self.points,), dtype=np.float32)

        mono = buf.mean(axis=1).astype(np.float32)
        n = mono.shape[0]
        idx = np.linspace(0, n - 1, self.points).astype(np.int32)
        w = mono[idx]

        m = float(np.max(np.abs(w))) if w.size else 0.0
        if m > 1e-6:
            w = w / m
        return w.astype(np.float32)


def _draw_wave(
    frame: np.ndarray,
    rc: Rect,
    wave: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int,
    inset: int = 10,
) -> None:
    if wave.size < 2:
        return

    x0 = rc.x0 + inset
    x1 = rc.x1 - inset
    y0 = rc.y0 + inset
    y1 = rc.y1 - inset

    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return

    mid_y = (y0 + y1) // 2
    amp = max(4, int((y1 - y0) * 0.35))

    n = wave.shape[0]
    xs = np.linspace(x0, x1, n).astype(np.int32)
    ys = (mid_y - (wave * amp)).astype(np.int32)

    pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.line(frame, (x0, mid_y), (x1, mid_y), (80, 80, 80), 1, cv2.LINE_AA)


def draw_waveforms(
    frame: np.ndarray,
    rects: List[Rect],
    bank: WaveformBank,
    num_loaded: int,
    playing_pad: Optional[int],
    playing_progress: Optional[float],
) -> None:
    base_col = (115, 115, 115)
    active_col = (255, 255, 255)

    for i in range(min(num_loaded, len(rects), len(bank.waves))):
        rc = rects[i]
        wv = bank.waves[i]

        if playing_pad == i:
            _draw_wave(frame, rc, wv, (40, 40, 40), thickness=4, inset=10)
            _draw_wave(frame, rc, wv, active_col, thickness=2, inset=10)

            if playing_progress is not None:
                p = float(np.clip(playing_progress, 0.0, 1.0))
                x0 = rc.x0 + 10
                x1 = rc.x1 - 10
                x = int(x0 + p * (x1 - x0))
                cv2.line(frame, (x, rc.y0 + 10), (x, rc.y1 - 10), (255, 255, 255), 2, cv2.LINE_AA)

            cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (255, 255, 255), 4)

        else:
            _draw_wave(frame, rc, wv, base_col, thickness=1, inset=10)


# =========================
# Sequencer drawing helpers
# =========================
def draw_sequencer_grid(
    frame: np.ndarray,
    cell_rects: List[List[Rect]],
    pattern: np.ndarray,          # shape (tracks, steps) bool
    playhead_step: int,
    track_labels: List[str],
) -> None:
    """
    Draws a 2D sequencer grid over `frame`.
    cell_rects[r][c] are Rects in pixel space.
    """
    tracks, steps = pattern.shape
    for r in range(tracks):
        # label area (left of first cell)
        first = cell_rects[r][0]
        cv2.putText(frame, track_labels[r], (first.x0 - 88, first.y0 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)

        for c in range(steps):
            rc = cell_rects[r][c]
            is_on = bool(pattern[r, c])
            is_head = (c == playhead_step)

            if is_head:
                cv2.rectangle(frame, (rc.x0 - 2, rc.y0 - 2), (rc.x1 + 2, rc.y1 + 2), (90, 90, 150), 2)

            if is_on:
                cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (230, 230, 230), -1)
                cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (30, 30, 30), 2)
            else:
                cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (120, 120, 120), 2)
