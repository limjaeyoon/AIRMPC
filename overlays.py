from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import math

from config import MAX_SAMPLER_PADS, SEQ_TRACKS, STEPS_PER_BAR
from settings import AudioPrefs, query_devices
from visualizer import Rect, WaveformBank, draw_waveforms, draw_sequencer_grid


# -------------------------
# Sampler overlay
# -------------------------
@dataclass(frozen=True)
class GridRect:
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: int, y: int) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1


class SamplerOverlay:
    def __init__(self) -> None:
        self._last_wh: Optional[Tuple[int, int]] = None
        self.rects: List[GridRect] = []
        self._viz_rects: List[Rect] = []

        # layout tuning
        self.grid_rows = 4
        self.grid_cols = 4
        self.margin_frac = 0.06
        self.gap_frac = 0.012

        self.show_waveforms = True
        self._wf_bank: Optional[WaveformBank] = None

    def set_waveforms(self, samples: List[np.ndarray]) -> None:
        self._wf_bank = WaveformBank(samples, points=96)

    def compute(self, w: int, h: int) -> None:
        if self._last_wh == (w, h) and self.rects:
            return
        self._last_wh = (w, h)

        margin_x = int(self.margin_frac * w)
        margin_y = int(self.margin_frac * h)
        gap_x = int(self.gap_frac * w)
        gap_y = int(self.gap_frac * h)

        avail_w = w - 2 * margin_x - (self.grid_cols - 1) * gap_x
        avail_h = h - 2 * margin_y - (self.grid_rows - 1) * gap_y

        pad_w = max(1, avail_w // self.grid_cols)
        pad_h = max(1, avail_h // self.grid_rows)

        self.rects = []
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                x0 = margin_x + c * (pad_w + gap_x)
                y0 = margin_y + r * (pad_h + gap_y)
                x1 = x0 + pad_w
                y1 = y0 + pad_h
                self.rects.append(GridRect(x0, y0, x1, y1))

        self._viz_rects = [Rect(r.x0, r.y0, r.x1, r.y1) for r in self.rects]

    def hit_test(self, x: int, y: int, num_loaded: int) -> Optional[int]:
        for i, rc in enumerate(self.rects):
            if i >= num_loaded:
                continue
            if rc.contains(x, y):
                return i
        return None

    def draw(
        self,
        frame: np.ndarray,
        num_loaded: int,
        playing_pad: Optional[int],
        playing_prog: Optional[float],
        hand_targets: List[Optional[int]],
        hand_states: List[Tuple[Optional[int], Optional[int]]],  # (armed, held)
        hand_colors: List[Tuple[int, int, int]],
    ) -> None:
        # base
        for i, rc in enumerate(self.rects):
            is_empty = i >= num_loaded
            col = (90, 90, 90) if is_empty else (140, 140, 140)
            thick = 1 if is_empty else 2
            cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), col, thick)
            label = f"{i+1:02d}" if not is_empty else "--"
            cv2.putText(frame, label, (rc.x0 + 10, rc.y0 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)

        # waveforms
        if self.show_waveforms and self._wf_bank is not None:
            draw_waveforms(frame, self._viz_rects, self._wf_bank, num_loaded, playing_pad, playing_prog)

        # hand overlays
        for hi in range(len(hand_targets)):
            stable = hand_targets[hi]
            armed, held = hand_states[hi]
            col = hand_colors[hi]

            def outline(pad: Optional[int], color, thick):
                if pad is None or pad >= num_loaded:
                    return
                rc = self.rects[pad]
                cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), color, thick)

            outline(stable, col, 3)
            outline(armed, col, 3)
            outline(held, (255, 255, 255), 4)


# -------------------------
# Sequencer overlay
# -------------------------
class SequencerOverlay:
    def __init__(self) -> None:
        self._last_wh: Optional[Tuple[int, int]] = None
        self.cell_rects: List[List[Rect]] = []

        # pattern (tracks x steps)
        self.pattern = np.zeros((len(SEQ_TRACKS), STEPS_PER_BAR), dtype=np.uint8)

        # layout tuning
        self.margin_frac = 0.10
        self.gap_frac = 0.010
        self.cell_aspect = 1.0  # square-ish

    def compute(self, w: int, h: int) -> None:
        if self._last_wh == (w, h) and self.cell_rects:
            return
        self._last_wh = (w, h)

        tracks = len(SEQ_TRACKS)
        steps = STEPS_PER_BAR

        margin_x = int(self.margin_frac * w)
        margin_y = int(self.margin_frac * h)
        gap_x = int(self.gap_frac * w)
        gap_y = int(self.gap_frac * h)

        label_w = 96  # pixels for track labels (left)
        avail_w = w - 2 * margin_x - label_w - (steps - 1) * gap_x
        avail_h = h - 2 * margin_y - (tracks - 1) * gap_y

        cell_w = max(10, avail_w // steps)
        cell_h = max(10, int(cell_w * self.cell_aspect))
        # fit height if needed
        if tracks * cell_h + (tracks - 1) * gap_y > avail_h:
            cell_h = max(10, avail_h // tracks)
            cell_w = max(10, cell_h)

        x_start = margin_x + label_w
        y_start = margin_y

        self.cell_rects = []
        for r in range(tracks):
            row: List[Rect] = []
            y0 = y_start + r * (cell_h + gap_y)
            for c in range(steps):
                x0 = x_start + c * (cell_w + gap_x)
                row.append(Rect(x0, y0, x0 + cell_w, y0 + cell_h))
            self.cell_rects.append(row)

    def hit_test(self, x: int, y: int) -> Optional[int]:
        tracks = len(self.cell_rects)
        if tracks == 0:
            return None
        steps = len(self.cell_rects[0])
        for r in range(tracks):
            for c in range(steps):
                rc = self.cell_rects[r][c]
                if rc.x0 <= x < rc.x1 and rc.y0 <= y < rc.y1:
                    return r * STEPS_PER_BAR + c
        return None

    def toggle(self, target_id: int) -> Tuple[int, int, bool]:
        r = int(target_id // STEPS_PER_BAR)
        c = int(target_id % STEPS_PER_BAR)
        if 0 <= r < self.pattern.shape[0] and 0 <= c < self.pattern.shape[1]:
            self.pattern[r, c] = 0 if self.pattern[r, c] else 1
            return r, c, bool(self.pattern[r, c])
        return 0, 0, False

    def draw(self, frame: np.ndarray, playhead_step: int) -> None:
        draw_sequencer_grid(frame, self.cell_rects, self.pattern.astype(bool), int(playhead_step), SEQ_TRACKS)



# -------------------------
# Chopper overlay (Slice mode)
# -------------------------
class ChopperOverlay:
    """
    One-shot chopper: load a source wav buffer, place slice markers,
    and map up to 16 slices into the sampler pads in left->right order.

    Interaction model (pinch/press):
      - Hover over waveform; DOUBLE pinch/press adds a slice marker.
      - Pinch/press on an existing marker and hold to drag it left/right.
      - Marker movement is bounded by neighbors and waveform endpoints.
    """

    def __init__(self, max_slices: int = MAX_SAMPLER_PADS) -> None:
        self.max_slices = int(max(1, max_slices))
        self._last_wh: Optional[Tuple[int, int]] = None

        self.wave_rc: Optional[Rect] = None
        self.src_buf: Optional[np.ndarray] = None
        self.src_name: str = "01.wav"

        # internal markers (sample indices, sorted, excluding endpoints)
        self.markers: List[int] = []

        # waveform draw cache (min/max per pixel column)
        self._peaks_min: Optional[np.ndarray] = None
        self._peaks_max: Optional[np.ndarray] = None
        self._peaks_w: int = 0
        self._needs_peaks: bool = True

        # gesture params
        self.double_press_sec: float = 0.35
        self.double_press_px: int = 70
        self.marker_pick_px: int = 16
        self.min_gap_samples: int = 64   # prevent zero-length slices

        # per-hand last press for double-pinch on waveform body
        self._last_wave_press: Dict[int, Tuple[float, Optional[int]]] = {0: (-1e9, None), 1: (-1e9, None), 2: (-1e9, None)}  # 2 = mouse

        # drawing params
        self.margin_frac_x = 0.06
        self.margin_frac_y = 0.12
        self.wave_h_frac = 0.38

    def set_source(self, buf: np.ndarray, name: str = "01.wav") -> None:
        self.src_buf = np.asarray(buf)
        self.src_name = str(name)
        self.markers = []
        self._needs_peaks = True

    def reset_markers(self) -> None:
        self.markers = []
        self._last_wave_press = {0: (-1e9, None), 1: (-1e9, None)}

    def compute(self, w: int, h: int) -> None:
        if self._last_wh == (w, h) and self.wave_rc is not None:
            return
        self._last_wh = (w, h)

        mx = int(self.margin_frac_x * w)
        my = int(self.margin_frac_y * h)
        ww = max(200, w - 2 * mx)
        wh = int(self.wave_h_frac * h)

        x0 = mx
        y0 = my
        self.wave_rc = Rect(x0, y0, x0 + ww, y0 + wh)

        self._needs_peaks = True

    def _compute_peaks(self) -> None:
        if self.wave_rc is None or self.src_buf is None:
            self._peaks_min = None
            self._peaks_max = None
            return

        width = int(max(8, self.wave_rc.w))
        if (not self._needs_peaks) and self._peaks_min is not None and self._peaks_w == width:
            return

        mono = self.src_buf
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        mono = mono.astype(np.float32, copy=False)
        n = int(mono.shape[0])
        if n <= 1:
            self._peaks_min = np.zeros((width,), dtype=np.float32)
            self._peaks_max = np.zeros((width,), dtype=np.float32)
            self._peaks_w = width
            self._needs_peaks = False
            return

        # normalize for display
        m = float(np.max(np.abs(mono))) if mono.size else 0.0
        if m > 1e-6:
            mono = mono / m

        # min/max per column
        edges = np.linspace(0, n, num=width + 1, dtype=np.int64)
        pmin = np.zeros((width,), dtype=np.float32)
        pmax = np.zeros((width,), dtype=np.float32)
        for i in range(width):
            a = int(edges[i])
            b = int(edges[i + 1])
            if b <= a:
                b = min(n, a + 1)
            seg = mono[a:b]
            pmin[i] = float(np.min(seg))
            pmax[i] = float(np.max(seg))

        self._peaks_min = pmin
        self._peaks_max = pmax
        self._peaks_w = width
        self._needs_peaks = False

    def _x_to_sample(self, x: int) -> int:
        assert self.wave_rc is not None and self.src_buf is not None
        x = int(np.clip(x, self.wave_rc.x0, self.wave_rc.x1 - 1))
        frac = (x - self.wave_rc.x0) / float(max(1, self.wave_rc.w - 1))
        n = int(self.src_buf.shape[0])
        return int(np.clip(int(frac * (n - 1)), 0, n - 1))

    def _sample_to_x(self, s: int) -> int:
        assert self.wave_rc is not None and self.src_buf is not None
        n = int(self.src_buf.shape[0])
        if n <= 1:
            return self.wave_rc.x0
        frac = float(np.clip(s, 0, n - 1)) / float(n - 1)
        return int(self.wave_rc.x0 + frac * float(self.wave_rc.w - 1))

    def hit_test(self, x: int, y: int) -> Optional[int]:
        """
        Returns:
          None  -> outside chopper UI
          0     -> waveform body (double press adds marker)
          1..15 -> specific marker index + 1 (pinch-hold drags)
        """
        if self.wave_rc is None:
            return None
        if not (self.wave_rc.x0 <= x < self.wave_rc.x1 and self.wave_rc.y0 <= y < self.wave_rc.y1):
            return None

        # prefer markers if close
        if self.src_buf is not None and self.markers:
            best_i = None
            best_dx = 1e9
            for i, s in enumerate(self.markers):
                mx = self._sample_to_x(s)
                dx = abs(int(x) - int(mx))
                if dx < best_dx:
                    best_dx = dx
                    best_i = i
            if best_i is not None and best_dx <= self.marker_pick_px:
                return int(best_i) + 1

        return 0

    def handle_trigger(self, hand_id: int, target_id: int, pointer_x: int, now_s: float) -> bool:
        """
        Returns True if this trigger causes a marker change (add).
        Marker moves happen in handle_drag().
        """
        hand_id = int(hand_id)
        target_id = int(target_id)
        pointer_x = int(pointer_x)

        if target_id != 0:
            # any non-wave trigger cancels pending double-press
            self._last_wave_press[hand_id] = (-1e9, None)
            return False

        last_ts, last_x = self._last_wave_press.get(hand_id, (-1e9, None))
        if (now_s - float(last_ts)) <= self.double_press_sec and last_x is not None and abs(pointer_x - int(last_x)) <= self.double_press_px:
            # double pinch/press: add marker
            self._last_wave_press[hand_id] = (-1e9, None)
            if self.wave_rc is None or self.src_buf is None:
                return False
            self._add_marker_sample(self._x_to_sample(pointer_x))
            return True

        # arm for second press
        self._last_wave_press[hand_id] = (float(now_s), int(pointer_x))
        return False

    def handle_drag(self, marker_idx: int, pointer_x: int) -> bool:
        """
        Drag marker (bounded by neighbors). Returns True if marker moved.
        """
        if self.wave_rc is None or self.src_buf is None:
            return False
        if not (0 <= int(marker_idx) < len(self.markers)):
            return False

        marker_idx = int(marker_idx)
        n = int(self.src_buf.shape[0])

        # bounds
        left = 0
        right = n - 1
        if marker_idx - 1 >= 0:
            left = int(self.markers[marker_idx - 1]) + self.min_gap_samples
        if marker_idx + 1 < len(self.markers):
            right = int(self.markers[marker_idx + 1]) - self.min_gap_samples

        left = int(np.clip(left, 0, n - 1))
        right = int(np.clip(right, 0, n - 1))
        if right <= left:
            return False

        s = self._x_to_sample(int(pointer_x))
        s = int(np.clip(s, left, right))
        if s == int(self.markers[marker_idx]):
            return False
        self.markers[marker_idx] = s
        return True

    def _add_marker_sample(self, s: int) -> None:
        if self.src_buf is None:
            return
        n = int(self.src_buf.shape[0])
        s = int(np.clip(s, 0, n - 1))

        if len(self.markers) >= (self.max_slices - 1):
            return

        # reject if too close to existing markers/endpoints
        all_pts = [0] + list(self.markers) + [n - 1]
        for p in all_pts:
            if abs(int(s) - int(p)) < self.min_gap_samples:
                return

        self.markers.append(s)
        self.markers.sort()

    def _snap_zero_crossing(self, mono: np.ndarray, idx: int, lo: int, hi: int, win: int = 256) -> int:
        """Snap a boundary index to a nearby zero-crossing (or near-zero) to reduce clicks.

        The returned index is clipped to [lo, hi].
        """
        idx = int(idx)
        lo = int(lo)
        hi = int(hi)
        if mono is None:
            return int(max(lo, min(hi, idx)))
        n = int(mono.shape[0])
        if n <= 2:
            return int(max(lo, min(hi, idx)))

        idx = int(max(0, min(n - 2, idx)))
        a = int(max(lo, idx - win))
        b = int(min(hi, idx + win))
        a = int(max(0, min(n - 2, a)))
        b = int(max(0, min(n - 2, b)))

        if b <= a:
            return int(max(lo, min(hi, idx)))

        seg = mono[a : b + 2]
        # Find sign changes (zero crossings)
        s0 = seg[:-1]
        s1 = seg[1:]
        zc = np.where((s0 == 0.0) | (s0 * s1 < 0.0))[0]
        if zc.size > 0:
            # Choose closest to idx
            cand = a + int(zc[np.argmin(np.abs((a + zc) - idx))]) + 1
            return int(max(lo, min(hi, cand)))

        # Fallback: choose the sample with minimal absolute value near idx
        absseg = np.abs(seg[:-1])
        cand = a + int(np.argmin(absseg))
        return int(max(lo, min(hi, cand)))


    def build_pad_bank(self) -> List[np.ndarray]:
        """
        Returns a max_slices-length list of buffers:
          - If no markers: pad 1 plays full audio (declicked), others silent.
          - If markers exist: pads 1..N are slices, in order (declicked + snapped).
        """
        if self.src_buf is None:
            return [np.zeros((1, 2), dtype=np.float32) for _ in range(self.max_slices)]

        src = np.asarray(self.src_buf, dtype=np.float32)
        if src.ndim == 1:
            src = src[:, None]
        ch = int(src.shape[1])
        silence = np.zeros((1, ch), dtype=np.float32)

        # Mono view for zero-crossing snapping
        mono = src[:, 0]

        n = int(src.shape[0])

        if not self.markers:
            pads = [self._fade(src)] + [silence.copy() for _ in range(self.max_slices - 1)]
            return pads[: self.max_slices]

        # Base cut points in samples
        cuts = [0] + [int(x) for x in self.markers] + [n]
        cuts = [int(max(0, min(n, c))) for c in cuts]
        cuts = sorted(set(cuts))
        if cuts[0] != 0:
            cuts = [0] + cuts
        if cuts[-1] != n:
            cuts = cuts + [n]

        # Snap interior boundaries to zero-crossings, but keep ordering
        snapped = list(cuts)
        for i in range(1, len(cuts) - 1):
            lo = cuts[i - 1] + 1
            hi = cuts[i + 1] - 1
            if lo >= hi:
                snapped[i] = cuts[i]
                continue
            s = self._snap_zero_crossing(mono, cuts[i], lo=lo, hi=hi, win=256)
            snapped[i] = int(s)

        cuts = snapped

        slices: List[np.ndarray] = []
        for i in range(len(cuts) - 1):
            a = int(cuts[i])
            b = int(cuts[i + 1])
            if b <= a + 2:
                continue
            seg = src[a:b, :]
            slices.append(self._fade(seg))

        pads = slices[: self.max_slices]
        if len(pads) < self.max_slices:
            pads.extend([silence.copy() for _ in range(self.max_slices - len(pads))])
        return pads


    def _fade(self, buf: np.ndarray) -> np.ndarray:
        """Short, perceptually-transparent declick fade-in/out.

        We keep this very short to avoid the "tiny silence" feeling at slice starts.
        """
        b = np.ascontiguousarray(buf, dtype=np.float32)
        n = int(b.shape[0])
        if n < 16:
            return b

        # ~1.5ms at 44.1kHz, ~1.3ms at 48kHz
        fade = min(64, n // 2)
        if fade <= 1:
            return b

        # Half-cosine ramps (smoother than linear)
        t = np.linspace(0.0, math.pi / 2.0, fade, endpoint=False, dtype=np.float32)
        ramp = (np.sin(t)).astype(np.float32)[:, None]

        b[:fade, :] *= ramp
        b[-fade:, :] *= ramp[::-1, :]
        return b
    def draw(
        self,
        frame: np.ndarray,
        pointer_xy: List[Optional[Tuple[int, int]]],
        hand_targets: List[Optional[int]],
        hand_states: List[Tuple[Optional[int], Optional[int]]],
        hand_colors: List[Tuple[int, int, int]],
    ) -> None:
        if self.wave_rc is None:
            return

        self._compute_peaks()

        rc = self.wave_rc

        # panel
        cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (20, 20, 20), -1)
        cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (160, 160, 160), 2)

        # waveform
        if self._peaks_min is not None and self._peaks_max is not None:
            mid = (rc.y0 + rc.y1) // 2
            amp = max(8, int(rc.h * 0.42))
            for i in range(min(rc.w, int(self._peaks_min.shape[0]))):
                x = rc.x0 + i
                y1 = int(mid - self._peaks_max[i] * amp)
                y2 = int(mid - self._peaks_min[i] * amp)
                cv2.line(frame, (x, y1), (x, y2), (220, 220, 220), 1)

            cv2.line(frame, (rc.x0 + 1, mid), (rc.x1 - 1, mid), (70, 70, 70), 1, cv2.LINE_AA)

        # markers
        for i, s in enumerate(self.markers):
            mx = self._sample_to_x(int(s))
            col = (0, 200, 255)
            cv2.line(frame, (mx, rc.y0 + 2), (mx, rc.y1 - 2), col, 2, cv2.LINE_AA)
            cv2.rectangle(frame, (mx - 4, rc.y0 + 4), (mx + 4, rc.y0 + 14), col, -1)

        # hands hover + held highlight
        for hi, xy in enumerate(pointer_xy):
            if xy is None:
                continue
            px, py = xy
            if not (rc.x0 <= px < rc.x1 and rc.y0 <= py < rc.y1):
                continue

            stable = hand_targets[hi]
            armed, held = hand_states[hi]
            col = hand_colors[hi]

            # hover line
            cv2.line(frame, (px, rc.y0 + 2), (px, rc.y1 - 2), col, 1, cv2.LINE_AA)

            # highlight held marker
            if held is not None and held >= 1:
                mi = int(held) - 1
                if 0 <= mi < len(self.markers):
                    mx = self._sample_to_x(int(self.markers[mi]))
                    cv2.line(frame, (mx, rc.y0 + 1), (mx, rc.y1 - 1), (255, 255, 255), 4, cv2.LINE_AA)

        # text
        title = f"CHOPPER — source: {self.src_name} | slices: {max(1, len(self.markers)+1) if self.src_buf is not None else 0}/16"
        help1 = "double pinch/press on waveform: add slice | pinch-hold marker: drag | r: reset slices"
        cv2.putText(frame, title, (rc.x0, rc.y0 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, help1, (rc.x0, rc.y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)


class LooperOverlay:
    """Simple 2x2 looper control surface.

    Targets:
      0: REC / ARM
      1: PLAY/PAUSE
      2: CLEAR
      3: BARS (cycles 1/2/4/8/16...; MVP starts at 4)
    """

    def __init__(self) -> None:
        self.btns: List[Rect] = []
        self._bars: int = 4

    def layout(self, w: int, h: int) -> None:
        # bottom control area
        pad = int(min(w, h) * 0.02)
        area_h = int(h * 0.28)
        y0 = h - area_h - pad
        y1 = h - pad
        x0 = pad
        x1 = w - pad

        # 2x2 grid
        mx = (x0 + x1) // 2
        my = (y0 + y1) // 2
        self.btns = [
            Rect(x0, y0, mx - pad, my - pad),
            Rect(mx + pad, y0, x1, my - pad),
            Rect(x0, my + pad, mx - pad, y1),
            Rect(mx + pad, my + pad, x1, y1),
        ]

    def hit_test(self, x: int, y: int) -> Optional[int]:
        for i, rc in enumerate(self.btns):
            if rc.contains(int(x), int(y)):
                return i
        return None

    def draw(
        self,
        frame: np.ndarray,
        pointer_xy: List[Optional[Tuple[int, int]]],
        hand_states: List[Tuple[bool, Optional[int]]],
        hand_colors: List[Tuple[int, int, int]],
        # NOTE: main.py may pass either `looper_state=` (newer) or
        # `loop_state=` (older) depending on the branch.
        looper_state: str = "EMPTY",
        loop_state: Optional[str] = None,
        bars: int = 4,
        rec_prog: Optional[float] = None,
        play_prog: Optional[float] = None,
    ) -> None:
        if loop_state is not None:
            looper_state = str(loop_state)
        h, w = frame.shape[:2]
        if not self.btns:
            self.layout(w, h)

        # background panel
        panel = Rect(self.btns[0].x0, self.btns[0].y0, self.btns[3].x1, self.btns[3].y1)
        cv2.rectangle(frame, (panel.x0 - 8, panel.y0 - 44), (panel.x1 + 8, panel.y1 + 8), (0, 0, 0), -1)
        cv2.rectangle(frame, (panel.x0 - 8, panel.y0 - 44), (panel.x1 + 8, panel.y1 + 8), (40, 40, 40), 2)

        title = f"LOOPER — {looper_state} | {bars} bar(s)"
        cv2.putText(frame, title, (panel.x0, panel.y0 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        labels = ["REC/ARM", "PLAY", "CLEAR", "BARS"]
        sub = [
            "tap to arm / stop",
            "pause/resume",
            "erase loop",
            "cycle length",
        ]

        # buttons
        for i, rc in enumerate(self.btns):
            cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (12, 12, 12), -1)
            cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), (70, 70, 70), 2)

            cx = rc.x0 + 16
            cy = rc.y0 + 36
            cv2.putText(frame, labels[i], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, sub[i], (cx, cy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1, cv2.LINE_AA)

            if i == 0 and rec_prog is not None:
                # record progress bar
                bar_w = rc.w - 32
                bar_h = 10
                bx0 = rc.x0 + 16
                by0 = rc.y1 - 20
                cv2.rectangle(frame, (bx0, by0), (bx0 + bar_w, by0 + bar_h), (40, 40, 40), -1)
                fill = int(bar_w * float(np.clip(rec_prog, 0.0, 1.0)))
                cv2.rectangle(frame, (bx0, by0), (bx0 + fill, by0 + bar_h), (0, 200, 255), -1)
            if i == 1 and play_prog is not None:
                # playhead indicator
                bx0 = rc.x0 + 16
                bx1 = rc.x1 - 16
                by = rc.y1 - 18
                cv2.line(frame, (bx0, by), (bx1, by), (60, 60, 60), 2)
                px = int(bx0 + (bx1 - bx0) * float(np.clip(play_prog, 0.0, 1.0)))
                cv2.circle(frame, (px, by), 6, (255, 255, 255), -1)

            if i == 3:
                cv2.putText(frame, f"{bars} bars", (rc.x0 + 16, rc.y1 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # hover + held highlight
        for hi, xy in enumerate(pointer_xy):
            if xy is None:
                continue
            px, py = xy
            for bi, rc in enumerate(self.btns):
                if not rc.contains(px, py):
                    continue
                col = hand_colors[hi]
                cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), col, 2)
                # held
                armed, held = hand_states[hi]
                if held == bi:
                    cv2.rectangle(frame, (rc.x0 + 3, rc.y0 + 3), (rc.x1 - 3, rc.y1 - 3), col, 3)



# -------------------------
# Settings overlay
# -------------------------
class SettingsOverlay:
    """Minimal Ableton-style audio settings UI.

    Controls (in Settings mode):
      - Up/Down (or i/k): select field
      - Left/Right (or j/l): change value
      - Enter: apply (save + restart audio)
      - Esc: cancel
      - r: refresh device list
    """

    def __init__(self, prefs: AudioPrefs) -> None:
        self.prefs = AudioPrefs(
            input_device=prefs.input_device,
            output_device=prefs.output_device,
            sample_rate=int(prefs.sample_rate),
            blocksize=int(prefs.blocksize),
            latency=str(prefs.latency),
            monitor_enabled=bool(prefs.monitor_enabled),
            monitor_gain=float(prefs.monitor_gain),
        )
        self.cursor: int = 0

        self._devs = []
        self._devmap: Dict[int, Dict] = {}
        self._input_opts: List[Optional[int]] = []
        self._output_opts: List[Optional[int]] = []

        # keep choices intentionally minimal
        self._sr_opts = [0, 44100, 48000, 96000]
        self._buf_opts = [0, 128, 512, 1024]
        self._lat_opts = ["low", "high"]

        self.refresh_devices()

    def refresh_devices(self) -> None:
        self._devs = query_devices()
        self._devmap = {int(d["index"]): d for d in self._devs if "index" in d}

        in_list = [int(d["index"]) for d in self._devs if int(d.get("max_input_channels", 0)) >= 1]
        out_list = [int(d["index"]) for d in self._devs if int(d.get("max_output_channels", 0)) >= 2]

        self._input_opts = [None] + in_list
        self._output_opts = [None] + out_list

        if self.prefs.input_device not in self._input_opts:
            self.prefs.input_device = None
        if self.prefs.output_device not in self._output_opts:
            self.prefs.output_device = None

    def _name_for(self, dev: Optional[int], kind: str) -> str:
        if dev is None:
            return "Default"
        d = self._devmap.get(int(dev))
        if not d:
            return f"{kind} #{int(dev)}"
        return f"{d.get('name', kind)} (#{int(dev)})"

    def _cycle(self, opts: List, cur, delta: int):
        if not opts:
            return cur
        try:
            i = opts.index(cur)
        except ValueError:
            i = 0
        i = (i + delta) % len(opts)
        return opts[i]

    def handle_key(self, key: int) -> Tuple[str, AudioPrefs]:
        # OpenCV: 255=no key
        if key in (-1, 255):
            return "none", self.prefs

        up = key in (82, ord("i"))
        down = key in (84, ord("k"))
        left = key in (81, ord("j"))
        right = key in (83, ord("l"))
        enter = key in (10, 13)
        esc = key == 27

        if key == ord("r"):
            self.refresh_devices()
            return "none", self.prefs

        if esc:
            return "cancel", self.prefs

        if enter:
            return "apply", self.prefs

        if up:
            self.cursor = max(0, self.cursor - 1)
            return "none", self.prefs
        if down:
            self.cursor = min(6, self.cursor + 1)
            return "none", self.prefs

        if left or right:
            delta = -1 if left else 1

            if self.cursor == 0:
                self.prefs.input_device = self._cycle(self._input_opts, self.prefs.input_device, delta)
            elif self.cursor == 1:
                self.prefs.output_device = self._cycle(self._output_opts, self.prefs.output_device, delta)
            elif self.cursor == 2:
                self.prefs.sample_rate = int(self._cycle(self._sr_opts, int(self.prefs.sample_rate), delta))
            elif self.cursor == 3:
                self.prefs.blocksize = int(self._cycle(self._buf_opts, int(self.prefs.blocksize), delta))
            elif self.cursor == 4:
                self.prefs.latency = str(self._cycle(self._lat_opts, str(self.prefs.latency), delta))
            elif self.cursor == 5:
                self.prefs.monitor_enabled = not bool(self.prefs.monitor_enabled)
            elif self.cursor == 6:
                g = float(self.prefs.monitor_gain)
                step = 0.05
                g = g + (step * float(delta))
                g = float(max(0.0, min(2.0, g)))
                self.prefs.monitor_gain = g

        return "none", self.prefs

    def draw(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        x0 = int(w * 0.10)
        x1 = int(w * 0.90)
        y0 = int(h * 0.12)
        y1 = int(h * 0.88)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
        frame[:] = cv2.addWeighted(overlay, 0.78, frame, 0.22, 0)

        cv2.rectangle(frame, (x0, y0), (x1, y1), (40, 40, 40), 2)

        title = "SETTINGS — Audio I/O"
        cv2.putText(frame, title, (x0 + 18, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)

        rows = [
            ("Input Device", self._name_for(self.prefs.input_device, "Input")),
            ("Output Device", self._name_for(self.prefs.output_device, "Output")),
            ("Sample Rate", "AUTO" if int(self.prefs.sample_rate) == 0 else str(int(self.prefs.sample_rate))),
            ("Buffer Size", "AUTO" if int(self.prefs.blocksize) == 0 else f"{int(self.prefs.blocksize)} frames"),
            ("Latency", str(self.prefs.latency).lower()),
            ("Input Monitor", "ON" if bool(self.prefs.monitor_enabled) else "OFF"),
            ("Monitor Gain", f"{float(self.prefs.monitor_gain):.2f}x"),
        ]

        y = y0 + 88
        line_h = 44
        for i, (k, v) in enumerate(rows):
            ry0 = y + i * line_h - 26
            ry1 = y + i * line_h + 10
            if i == self.cursor:
                cv2.rectangle(frame, (x0 + 12, ry0), (x1 - 12, ry1), (40, 40, 40), -1)
                cv2.rectangle(frame, (x0 + 12, ry0), (x1 - 12, ry1), (120, 120, 120), 2)

            cv2.putText(frame, k, (x0 + 24, y + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (220, 220, 220), 2, cv2.LINE_AA)
            cv2.putText(frame, v, (x0 + 320, y + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)

        help1 = "Up/Down (i/k) select | Left/Right (j/l) change | Enter apply | Esc cancel | r refresh"
        help2 = "Applying device/sample-rate/buffer/latency will restart the audio engine."
        cv2.putText(frame, help1, (x0 + 18, y1 - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, help2, (x0 + 18, y1 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)
