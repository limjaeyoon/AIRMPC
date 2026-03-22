import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
import os

from ascii import AsciiPrinter  # NEW

from config import (
    EXPECTED_SR,
    OUTPUT_CHANNELS,
    MAX_SAMPLER_PADS,
    SEQ_TRACKS,
    STEPS_PER_BAR,
    BEATS_PER_BAR,
    discover_sampler_samples,
    discover_drum_samples,
    MASTER_GAIN
)
from audio_engine import AudioEnginePoly
from settings import AudioPrefs, load_audio_prefs, save_audio_prefs, resolve_samplerate
from gesture import (
    HandObs,
    HandSlot,
    PressDetector,
    TargetStabilizer,
    assign_observations_to_slots,
    dist2,
    ema,
)
from overlays import SamplerOverlay, SequencerOverlay, ChopperOverlay, LooperOverlay, SettingsOverlay
from visualizer import Rect


# =========================
# Paths
# =========================
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample"
DRUM_DIR = BASE_DIR / "drum"

# =========================
# Camera
# =========================
CAM_INDEX = 0
MIRROR = True

CAP_WIDTH = 1280
CAP_HEIGHT = 720
CAP_FPS = 30

WINDOW_NAME = "AIRMPC - DEMO!!"


# =========================
# Global UI controls
# =========================
METRO_TID = 9000  # sentinel target id for global metronome toggle

def _metro_button_rect(w: int, h: int) -> Rect:
    pad = int(min(w, h) * 0.02)
    bw = int(min(w, h) * 0.18)
    bh = int(min(w, h) * 0.07)
    x1 = w - pad
    x0 = max(pad, x1 - bw)
    y0 = pad
    y1 = y0 + bh
    return Rect(x0, y0, x1, y1)

def _draw_metro_button(frame: np.ndarray, bpm: float, playing: bool, metro_on: bool) -> None:
    h, w = frame.shape[:2]
    rc = _metro_button_rect(w, h)
    bg = (22, 22, 22) if not metro_on else (30, 60, 30)
    bd = (70, 70, 70) if not metro_on else (90, 200, 120)
    cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), bg, -1)
    cv2.rectangle(frame, (rc.x0, rc.y0), (rc.x1, rc.y1), bd, 2)

    label = f"METRO: {'ON' if metro_on else 'OFF'}"
    sub = f"{int(round(bpm))} BPM | {'PLAY' if playing else 'STOP'}"
    cv2.putText(frame, label, (rc.x0 + 10, rc.y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, sub, (rc.x0 + 10, rc.y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)


# =========================
# Gesture tuning (ported from your sampler)
# =========================
SMOOTH_ALPHA = 0.65
PINCH_SMOOTH_ALPHA = 0.78

DWELL_FRAMES_TO_ARM = 1
PINCH_STABLE_FRAMES = 1
FAST_PRESS_STABLE_FRAMES = 2

PAD_COOLDOWN_SEC = 0.08

BASELINE_ALPHA = 0.08
BASELINE_BAND_FRAC = 0.10

PRESS_FRAC = 0.80
RELEASE_FRAC = 0.55

PINCH_CLOSING_DELTA_TH = 0.03

SPEED_SMOOTH_ALPHA = 0.45
SPEED_BLOCK_PX_PER_FRAME = 28.0

TARGET_STABLE_FRAMES = 2
TARGET_NONE_GRACE_FRAMES = 2
HAND_MISS_RESET_FRAMES = 12


# =========================
# Transport (Sequencer clock)
# =========================
class Transport:
    def __init__(self, bpm: float = 90.0) -> None:
        self.bpm = float(bpm)
        self.playing = True
        self.step = 0
        self._next_t = time.perf_counter()

    def step_period_s(self) -> float:
        # 16 steps per bar, 4 beats per bar -> 4 steps per beat
        return (60.0 / self.bpm) * (BEATS_PER_BAR / float(STEPS_PER_BAR))

    def toggle(self) -> None:
        self.playing = not self.playing
        self._next_t = time.perf_counter() + self.step_period_s()

    def set_bpm(self, bpm: float) -> None:
        self.bpm = float(max(1.0, bpm))

    def add_bpm(self, delta: float) -> None:
        self.set_bpm(self.bpm + float(delta))

    def update(self, now: float) -> List[int]:
        """
        Returns list of step indices that ticked since last call.
        """
        ticks: List[int] = []
        if not self.playing:
            return ticks

        # catch up (cap to avoid runaway)
        cap = 4
        period = self.step_period_s()
        while now >= self._next_t and cap > 0:
            self.step = (self.step + 1) % STEPS_PER_BAR
            ticks.append(self.step)
            self._next_t += period
            cap -= 1
        return ticks


# =========================
# Mouse support (optional convenience)
# =========================
class MouseState:
    """
    Mouse input support for AIRMPC.

    - Single click is used in Sampler/Sequencer modes (existing behavior).
    - In Chopper mode:
        * double-click (two clicks within DOUBLE_CLICK_SEC and within DOUBLE_CLICK_PX)
          on the waveform adds a slice marker (same as "double pinch").
        * click + drag on an existing marker moves it (bounded by neighbors).
    """
    DOUBLE_CLICK_SEC = 0.35
    DOUBLE_CLICK_PX = 60

    def __init__(self) -> None:
        self.x: int = 0
        self.y: int = 0
        self.is_down: bool = False

        self._click_xy: Optional[Tuple[int, int]] = None
        self._click_ts: float = 0.0

        self._up_flag: bool = False

        self._last_click_ts: float = -1e9
        self._last_click_xy: Tuple[int, int] = (0, 0)

        # Chopper drag state (marker index in [0..])
        self.drag_marker_idx: Optional[int] = None
        self.drag_dirty: bool = False

    def on_event(self, event, x: int, y: int) -> None:
        self.x = int(x)
        self.y = int(y)

        if event == cv2.EVENT_LBUTTONDOWN:
            now = time.time()
            # For sampler/sequencer we treat this as a click.
            self._click_xy = (self.x, self.y)
            self._click_ts = now

            # double-click detection (used by chopper via handle_trigger)
            dx = self.x - self._last_click_xy[0]
            dy = self.y - self._last_click_xy[1]
            if (now - self._last_click_ts) <= self.DOUBLE_CLICK_SEC and (dx * dx + dy * dy) <= (self.DOUBLE_CLICK_PX * self.DOUBLE_CLICK_PX):
                # keep click event; chopper uses internal double-press logic keyed by mouse-id=2
                self._last_click_ts = -1e9
                self._last_click_xy = (self.x, self.y)
            else:
                self._last_click_ts = now
                self._last_click_xy = (self.x, self.y)

            self.is_down = True

        elif event == cv2.EVENT_LBUTTONUP:
            self.is_down = False
            self._up_flag = True

        elif event == cv2.EVENT_MOUSEMOVE:
            # position updated above
            pass

    def pop_click(self) -> Optional[Tuple[int, int]]:
        xy = self._click_xy
        self._click_xy = None
        return xy

    def pop_up(self) -> bool:
        v = self._up_flag
        self._up_flag = False
        return v

# =========================
# Main
# =========================
def main() -> None:
    # 0 camera only, 1 sampler, 2 sequencer, 3 chopper
    # 0 cam-only, 1 sampler, 2 sequencer, 3 chopper, 4 looper
    mode = 0

    sampler_paths = discover_sampler_samples()
    sampler_found = len(sampler_paths)
    drum_paths = discover_drum_samples()

    if not sampler_paths:
        print("No sampler samples found in sample (expected 01.wav, 02.wav, ...). Sampler mode will be empty.")
    missing_drums = [n for n in SEQ_TRACKS if n not in drum_paths]
    if missing_drums:
        print(f"Missing drums in ./drum: {missing_drums}. Sequencer will still run but missing tracks won't sound.")

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAP_FPS)

    cv2.setUseOptimized(True)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    mouse = MouseState()

    def _mouse_cb(event, x, y, flags, param):
        mouse.on_event(event, x, y)

    cv2.setMouseCallback(WINDOW_NAME, _mouse_cb)

    # audio

    # ===== Audio Settings (persisted) =====
    prefs: AudioPrefs = load_audio_prefs()
    sr = resolve_samplerate(prefs.output_device, int(prefs.sample_rate))
    bs = int(prefs.blocksize) if int(prefs.blocksize) >= 0 else 0
    lat = "high" if str(prefs.latency).lower().startswith("h") else "low"


    audio = AudioEnginePoly(
        sampler_paths=sampler_paths,
        drum_paths=drum_paths,
        sample_rate=sr,
        out_channels=OUTPUT_CHANNELS,
        blocksize=bs,
        latency=lat,
        master_gain=MASTER_GAIN,
        max_voices=64,
        device=prefs.output_device,
        input_device=prefs.input_device,
        in_channels=1,
        monitor_enabled=bool(prefs.monitor_enabled),
        monitor_gain=float(prefs.monitor_gain),
    )
    # Cache the original source (sample/01.wav if present) for the chopper.
    chopper_source_buf = audio.sampler_bufs[0].copy() if len(audio.sampler_bufs) > 0 else None

    num_loaded = MAX_SAMPLER_PADS

    # transport is owned by the audio engine for tight timing
    audio.set_bpm(92.0)

    try:
        audio.set_monitor(bool(prefs.monitor_enabled), float(prefs.monitor_gain))
    except Exception:
        pass
    audio.set_playing(True)

    # overlays
    sampler_ui = SamplerOverlay()
    sampler_ui.set_waveforms(audio.get_sampler_buffers())
    sequencer_ui = SequencerOverlay()
    audio.set_sequencer_pattern(sequencer_ui.pattern, SEQ_TRACKS)

    # chopper
    chopper_ui = ChopperOverlay()
    # Source buffer is the first file in sample (01.wav) if present; applied when entering mode 3.
    if chopper_source_buf is not None:
        chopper_ui.set_source(chopper_source_buf, name="01.wav")

    # looper
    looper_ui = LooperOverlay()


    # Settings overlay state
    settings_ui: Optional[SettingsOverlay] = None
    prev_mode: int = 0

    def restart_audio(p: AudioPrefs) -> None:
        """Restart audio engine to apply device/SR/buffer changes."""
        nonlocal audio, sr, bs, lat, chopper_source_buf

        old_bpm, old_playing, _ = audio.get_transport_state()

        try:
            audio.close()
        except Exception:
            pass

        sr = resolve_samplerate(p.output_device, int(p.sample_rate))
        bs = int(p.blocksize) if int(p.blocksize) >= 0 else 0
        lat = "high" if str(p.latency).lower().startswith("h") else "low"

        audio = AudioEnginePoly(
            sampler_paths=sampler_paths,
            drum_paths=drum_paths,
            sample_rate=sr,
            out_channels=OUTPUT_CHANNELS,
            blocksize=bs,
            latency=lat,
            master_gain=MASTER_GAIN,
            max_voices=64,
            device=p.output_device,
            input_device=p.input_device,
            in_channels=1,
            monitor_enabled=bool(p.monitor_enabled),
            monitor_gain=float(p.monitor_gain),
        )

        audio.set_bpm(old_bpm)
        audio.set_playing(old_playing)
        audio.set_sequencer_pattern(sequencer_ui.pattern, SEQ_TRACKS)

        # refresh UI buffers
        sampler_ui.set_waveforms(audio.get_sampler_buffers())
        if audio.sampler_bufs:
            chopper_source_buf = audio.sampler_bufs[0].copy()
            chopper_ui.set_source(chopper_source_buf, os.path.basename(sampler_paths[0]))

        try:
            audio.set_monitor(bool(p.monitor_enabled), float(p.monitor_gain))
        except Exception:
            pass



    # ASCII HUD (NEW)
    # printer = AsciiPrinter(title="AIRMPC — Camera + Sampler + Sequencer", interval_s=0.15)
    # printer.start()

    # gesture slots
    MAX_TARGETS = max(MAX_SAMPLER_PADS, len(SEQ_TRACKS) * STEPS_PER_BAR)

    SLOT_COLORS = [(0, 255, 255), (255, 0, 255)]  # BGR
    slots: List[HandSlot] = [
        HandSlot(
            slot_id=0,
            color_bgr=SLOT_COLORS[0],
            detector=PressDetector(
                num_targets=MAX_TARGETS,
                baseline_alpha=BASELINE_ALPHA,
                baseline_band_frac=BASELINE_BAND_FRAC,
                press_frac=PRESS_FRAC,
                release_frac=RELEASE_FRAC,
                pinch_closing_delta_th=PINCH_CLOSING_DELTA_TH,
                dwell_frames_to_arm=DWELL_FRAMES_TO_ARM,
                pinch_stable_frames=PINCH_STABLE_FRAMES,
                fast_press_stable_frames=FAST_PRESS_STABLE_FRAMES,
                pad_cooldown_sec=PAD_COOLDOWN_SEC,
            ),
            stab=TargetStabilizer(),
        ),
        HandSlot(
            slot_id=1,
            color_bgr=SLOT_COLORS[1],
            detector=PressDetector(
                num_targets=MAX_TARGETS,
                baseline_alpha=BASELINE_ALPHA,
                baseline_band_frac=BASELINE_BAND_FRAC,
                press_frac=PRESS_FRAC,
                release_frac=RELEASE_FRAC,
                pinch_closing_delta_th=PINCH_CLOSING_DELTA_TH,
                dwell_frames_to_arm=DWELL_FRAMES_TO_ARM,
                pinch_stable_frames=PINCH_STABLE_FRAMES,
                fast_press_stable_frames=FAST_PRESS_STABLE_FRAMES,
                pad_cooldown_sec=PAD_COOLDOWN_SEC,
            ),
            stab=TargetStabilizer(),
        ),
    ]

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )


    t0 = time.time()
    frames = 0
    fps = 0.0

    last_trigger: Optional[int] = None
    last_trigger_ts: float = 0.0
    # Chopper drag commit state (avoid rebuilding pads every frame while dragging)
    hand_drag_idx: List[Optional[int]] = [None, None]
    hand_drag_dirty: List[bool] = [False, False]


    def reset_hands() -> None:
        for s in slots:
            s.detector.hard_reset()
            s.stab = TargetStabilizer()
            s.x_s = None
            s.y_s = None
            s.pinch_s = None
            s.pinch_raw_prev = None
            s.tip_raw_prev = None
            s.speed_s = None
            s.last_wrist = None
            s.handed_label = "-"
            s.miss_frames = 999

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if MIRROR:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            # compute overlay layouts for current frame size
            sampler_ui.compute(w, h)
            sequencer_ui.compute(w, h)
            chopper_ui.compute(w, h)
            # Looper layout must be available before hit_test (mouse + gesture)
            looper_ui.layout(w, h)

            # mediapipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # build observations
            obs: List[HandObs] = []
            if res.multi_hand_landmarks and res.multi_handedness:
                for hlm, hcls in zip(res.multi_hand_landmarks, res.multi_handedness):
                    label = hcls.classification[0].label
                    lm = hlm.landmark

                    def px(i: int) -> Tuple[float, float]:
                        return (lm[i].x * w, lm[i].y * h)

                    obs.append(
                        HandObs(
                            wrist=px(0),
                            thumb_tip=px(4),
                            index_mcp=px(5),
                            index_tip=px(8),
                            handed_label=label,
                        )
                    )

            assignment = assign_observations_to_slots(obs, slots)

            # active overlay & hit-test function
            def hit_test(xi: int, yi: int) -> Optional[int]:
                # Global controls (priority)
                if _metro_button_rect(w, h).contains(xi, yi):
                    return METRO_TID
                if mode == 1:
                    return sampler_ui.hit_test(xi, yi, num_loaded=num_loaded)
                if mode == 2:
                    return sequencer_ui.hit_test(xi, yi)
                if mode == 3:
                    return chopper_ui.hit_test(xi, yi)
                if mode == 4:
                    return looper_ui.hit_test(xi, yi)
                return None

            # process hands
            now = time.time()
            hand_targets: List[Optional[int]] = [None, None]
            hand_states: List[Tuple[Optional[int], Optional[int]]] = [(None, None), (None, None)]

            for si, slot in enumerate(slots):
                oi = assignment.get(si, None)
                if oi is None:
                    slot.miss_frames += 1
                    if slot.miss_frames >= HAND_MISS_RESET_FRAMES:
                        slot.detector.hard_reset()
                        slot.stab = TargetStabilizer()
                        slot.x_s = None
                        slot.y_s = None
                        slot.pinch_s = None
                        slot.pinch_raw_prev = None
                        slot.tip_raw_prev = None
                        slot.speed_s = None
                        slot.last_wrist = None
                        slot.handed_label = "-"
                    continue

                slot.miss_frames = 0
                o = obs[oi]
                slot.handed_label = o.handed_label
                slot.last_wrist = o.wrist

                # speed
                tip_raw = o.index_tip
                if slot.tip_raw_prev is not None:
                    speed_raw = dist2(tip_raw, slot.tip_raw_prev)
                    slot.speed_s = ema(slot.speed_s, speed_raw, SPEED_SMOOTH_ALPHA)
                else:
                    slot.speed_s = ema(slot.speed_s, 0.0, SPEED_SMOOTH_ALPHA)
                slot.tip_raw_prev = tip_raw
                speed_fast = (slot.speed_s is not None and slot.speed_s > SPEED_BLOCK_PX_PER_FRAME)

                # smoothed pointer
                slot.x_s = ema(slot.x_s, o.index_tip[0], SMOOTH_ALPHA)
                slot.y_s = ema(slot.y_s, o.index_tip[1], SMOOTH_ALPHA)

                # target
                raw_t = hit_test(int(slot.x_s), int(slot.y_s))

                # pinch ratio
                hand_scale = dist2(o.wrist, o.index_mcp)
                pinch_ratio_s: Optional[float] = None
                pinch_delta: Optional[float] = None
                if hand_scale > 1.0:
                    pinch_dist = dist2(o.thumb_tip, o.index_tip)
                    pinch_ratio_raw = pinch_dist / hand_scale

                    if slot.pinch_raw_prev is not None:
                        pinch_delta = slot.pinch_raw_prev - pinch_ratio_raw
                        pinch_delta = float(np.clip(pinch_delta, -0.25, 0.25))
                    slot.pinch_raw_prev = pinch_ratio_raw

                    slot.pinch_s = ema(slot.pinch_s, pinch_ratio_raw, PINCH_SMOOTH_ALPHA)
                    pinch_ratio_s = slot.pinch_s

                lock = slot.detector.held if slot.detector.state == "HELD" else None
                stable_t = slot.stab.update(raw_t, lock, TARGET_STABLE_FRAMES, TARGET_NONE_GRACE_FRAMES)

                trig = slot.detector.update(stable_t, pinch_ratio_s, pinch_delta, speed_fast, now)
                if trig is not None:
                    last_trigger = trig
                    last_trigger_ts = now
                    if trig == METRO_TID:
                        audio.toggle_metronome()
                    elif mode == 1:
                        audio.trigger_sampler(trig)
                    elif mode == 2:
                        r, c, is_on = sequencer_ui.toggle(trig)
                        audio.set_sequencer_pattern(sequencer_ui.pattern, SEQ_TRACKS)
                        # quick audition on toggle-on
                        if is_on:
                            audio.trigger_drum(SEQ_TRACKS[r])
                    elif mode == 3:
                        changed = chopper_ui.handle_trigger(si, trig, int(slot.x_s) if slot.x_s is not None else 0, now)
                        if changed:
                            pads = chopper_ui.build_pad_bank()
                            audio.set_sampler_buffers(pads)
                            sampler_ui.set_waveforms(audio.get_sampler_buffers())

                    elif mode == 4:
                        # Looper gesture controls:
                        # 0: REC/ARM, 1: PLAY/PAUSE, 2: CLEAR, 3: BARS
                        if trig == 0:
                            audio.looper_toggle_record()
                        elif trig == 1:
                            audio.looper_toggle_play()
                        elif trig == 2:
                            audio.looper_clear()
                        elif trig == 3:
                            _, cur_bars, _, _ = audio.get_looper_state()
                            cycle = [1, 2, 4, 8, 16]
                            try:
                                i = cycle.index(int(cur_bars))
                                new_bars = cycle[(i + 1) % len(cycle)]
                            except ValueError:
                                new_bars = 4
                            audio.looper_set_bars(new_bars)

                # draw pointer
                if slot.x_s is not None and slot.y_s is not None:
                    cv2.circle(frame, (int(slot.x_s), int(slot.y_s)), 10, slot.color_bgr, -1)
                    cv2.putText(
                        frame,
                        f"H{si+1}",
                        (int(slot.x_s) + 12, int(slot.y_s) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        slot.color_bgr,
                        2,
                        cv2.LINE_AA,
                    )

                hand_targets[si] = stable_t
                hand_states[si] = (slot.detector.armed, slot.detector.held)

                # Chopper marker drag (commit pads on release for stability/perf)
                if mode == 3 and slot.detector.state == "HELD" and slot.detector.held is not None and slot.detector.held >= 1:
                    mi = int(slot.detector.held) - 1
                    hand_drag_idx[si] = mi
                    moved = chopper_ui.handle_drag(mi, int(slot.x_s) if slot.x_s is not None else 0)
                    if moved:
                        hand_drag_dirty[si] = True
                else:
                    # If we were dragging and released, commit the updated slices once.
                    if mode == 3 and hand_drag_idx[si] is not None:
                        if hand_drag_dirty[si]:
                            pads = chopper_ui.build_pad_bank()
                            audio.set_sampler_buffers(pads)
                            sampler_ui.set_waveforms(audio.get_sampler_buffers())
                        hand_drag_idx[si] = None
                        hand_drag_dirty[si] = False
            # mouse click -> press
            click = mouse.pop_click()
            if click is not None:
                x, y = click
                tid = hit_test(x, y)
                if tid is not None:
                    last_trigger = tid
                    last_trigger_ts = now
                    if tid == METRO_TID:
                        audio.toggle_metronome()
                    elif mode == 1:
                        audio.trigger_sampler(tid)
                    elif mode == 2:
                        r, c, is_on = sequencer_ui.toggle(tid)
                        audio.set_sequencer_pattern(sequencer_ui.pattern, SEQ_TRACKS)
                        if is_on:
                            audio.trigger_drum(SEQ_TRACKS[r])
                    elif mode == 3:
                        # Chopper mouse controls:
                        # - double-click on waveform body (tid==0) -> add slice (same timing rules as double pinch)
                        # - click+drag marker (tid>0) -> move marker
                        if tid == 0:
                            changed = chopper_ui.handle_trigger(2, tid, int(x), now)  # 2 = mouse
                            if changed:
                                pads = chopper_ui.build_pad_bank()
                                audio.set_sampler_buffers(pads)
                                sampler_ui.set_waveforms(audio.get_sampler_buffers())
                        else:
                            mouse.drag_marker_idx = int(tid) - 1
                            mouse.drag_dirty = False

                    elif mode == 4:
                        # Looper mouse controls (same mapping as gesture targets)
                        # 0: REC/ARM, 1: PLAY/PAUSE, 2: CLEAR, 3: BARS
                        if tid == 0:
                            audio.looper_toggle_record()
                        elif tid == 1:
                            audio.looper_toggle_play()
                        elif tid == 2:
                            audio.looper_clear()
                        elif tid == 3:
                            _, cur_bars, _, _ = audio.get_looper_state()
                            cycle = [1, 2, 4, 8, 16]
                            try:
                                i = cycle.index(int(cur_bars))
                                new_bars = cycle[(i + 1) % len(cycle)]
                            except ValueError:
                                new_bars = 4
                            audio.looper_set_bars(new_bars)

            # chopper mouse drag -> move marker continuously (commit pads on release)
            if mode == 3 and mouse.is_down and mouse.drag_marker_idx is not None:
                moved = chopper_ui.handle_drag(mouse.drag_marker_idx, int(mouse.x))
                if moved:
                    mouse.drag_dirty = True

            if mode == 3 and mouse.pop_up():
                if mouse.drag_marker_idx is not None:
                    if mouse.drag_dirty:
                        pads = chopper_ui.build_pad_bank()
                        audio.set_sampler_buffers(pads)
                        sampler_ui.set_waveforms(audio.get_sampler_buffers())
                    mouse.drag_marker_idx = None
                    mouse.drag_dirty = False

            bpm, playing, playhead_step = audio.get_transport_state()
            # draw overlay on top of camera
            sampler_play_pad, sampler_play_prog = audio.get_sampler_play_state()

            if mode == 1:
                sampler_ui.draw(
                    frame,
                    num_loaded=num_loaded,
                    playing_pad=sampler_play_pad,
                    playing_prog=sampler_play_prog,
                    hand_targets=hand_targets,
                    hand_states=hand_states,
                    hand_colors=[s.color_bgr for s in slots],
                )
            elif mode == 2:
                sequencer_ui.draw(frame, playhead_step=playhead_step)

                # highlight hands on sequencer grid (optional)
                for si, t in enumerate(hand_targets):
                    if t is None:
                        continue
                    r = int(t // STEPS_PER_BAR)
                    c = int(t % STEPS_PER_BAR)
                    if 0 <= r < len(sequencer_ui.cell_rects) and 0 <= c < STEPS_PER_BAR:
                        rc = sequencer_ui.cell_rects[r][c]
                        col = slots[si].color_bgr
                        cv2.rectangle(frame, (rc.x0 - 3, rc.y0 - 3), (rc.x1 + 3, rc.y1 + 3), col, 3)


            elif mode == 3:
                pointer_xy: List[Optional[Tuple[int, int]]] = []
                for s in slots:
                    if s.x_s is None or s.y_s is None:
                        pointer_xy.append(None)
                    else:
                        pointer_xy.append((int(s.x_s), int(s.y_s)))
                chopper_ui.draw(
                    frame,
                    pointer_xy=pointer_xy,
                    hand_targets=hand_targets,
                    hand_states=hand_states,
                    hand_colors=[s.color_bgr for s in slots],
                )

            elif mode == 4:
                pointer_xy: List[Optional[Tuple[int, int]]] = []
                for s in slots:
                    if s.x_s is None or s.y_s is None:
                        pointer_xy.append(None)
                    else:
                        pointer_xy.append((int(s.x_s), int(s.y_s)))
                loop_state, loop_bars, rec_prog, play_prog = audio.get_looper_state()
                looper_ui.draw(
                    frame,
                    pointer_xy=pointer_xy,
                    hand_states=hand_states,
                    hand_colors=[s.color_bgr for s in slots],
                    looper_state=loop_state,
                    bars=int(loop_bars),
                    rec_prog=rec_prog,
                    play_prog=play_prog,
                )
            # HUD
            frames += 1
            if frames % 20 == 0:
                dt = time.time() - t0
                if dt > 0:
                    fps = frames / dt


            mode_name = (
                "CAM"
                if mode == 0
                else (
                    "SAMPLER"
                    if mode == 1
                    else ("SEQUENCER" if mode == 2 else ("CHOPPER" if mode == 3 else ("LOOPER" if mode == 4 else "SETTINGS")))
                )
            )
            hud1 = f"{fps:.0f}fps | mode={mode_name} | BPM={bpm:.0f} | {'PLAY' if playing else 'STOP'}"
            hud2 = "keys: 0 cam | 1 sampler | 2 sequencer | 3 chopper | 4 looper | 9 settings | space play/stop | up/down bpm | w waveforms | r reset slices | q quit | m metro"
            cv2.putText(frame, hud1, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, hud2, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1, cv2.LINE_AA)

            if mode == 9 and settings_ui is not None:
                settings_ui.draw(frame)
            elif mode == 1 and sampler_found == 0:
                cv2.putText(
                    frame,
                    "No samples found in sample (01.wav..).",
                    (12, 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (120, 120, 255),
                    2,
                    cv2.LINE_AA,
                )

            # ===== ASCII HUD update (NEW, does not affect functionality) =====
            # pattern density as % of active steps (only for 5x16 drum grid)
            try:
                pat = sequencer_ui.pattern
                density = 100.0 * float(np.count_nonzero(pat)) / float(pat.size) if pat.size else 0.0
            except Exception:
                density = None

            hands_state = []
            for si, slot in enumerate(slots):
                hands_state.append(
                    {
                        "id": si + 1,
                        "label": slot.handed_label,
                        "state": getattr(slot.detector, "state", "-"),
                        "armed": getattr(slot.detector, "armed", None),
                        "held": getattr(slot.detector, "held", None),
                        "target": hand_targets[si],
                        "pinch": slot.pinch_s,
                        "delta": None if slot.pinch_raw_prev is None else 0.0,  # placeholder if you want raw delta shown
                        "speed": slot.speed_s,
                        "fast": (slot.speed_s is not None and slot.speed_s > SPEED_BLOCK_PX_PER_FRAME),
                    }
                )

            # printer.update(
            #     mode=mode,
            #     bpm=bpm,
            #     playing=playing,
            #     step=playhead_step,
            #     fps=fps,
            #     num_loaded=num_loaded,
            #     drums_loaded=sum(1 for n in SEQ_TRACKS if n in drum_paths),
            #     pattern_density=density,
            #     last_trigger=last_trigger,
            #     last_trigger_age=(None if last_trigger is None else (time.time() - last_trigger_ts)),
            #     hands=hands_state,
            # )
            # ===============================================================



            # Global metronome button (visible in all modes)
            try:
                metro_on, _metro_gain = audio.get_metronome_state()
                _draw_metro_button(frame, bpm=bpm, playing=playing, metro_on=metro_on)
            except Exception:
                pass

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if mode != 9 and key == ord("m"):
                audio.toggle_metronome()

            # Settings mode: capture keys here and prevent them from affecting performance modes.
            if mode == 9 and settings_ui is not None:
                action, new_prefs = settings_ui.handle_key(int(key))
                if action == "apply":
                    prefs = new_prefs
                    save_audio_prefs(prefs)
                    restart_audio(prefs)
                    mode = prev_mode
                    reset_hands()
                    settings_ui = None
                elif action == "cancel":
                    mode = prev_mode
                    reset_hands()
                    settings_ui = None
                continue


            if key == ord("q"):
                break

            if key == ord("0"):
                mode = 0
                reset_hands()
            if key == ord("1"):
                mode = 1
                reset_hands()
            if key == ord("2"):
                mode = 2
                reset_hands()
            if key == ord("3"):
                mode = 3
                reset_hands()
                # Entering chopper: preserve existing slice markers across mode switches.
                # Only (re)load the original source if the chopper has no source yet.
                if chopper_ui.src_buf is None and chopper_source_buf is not None:
                    chopper_ui.set_source(chopper_source_buf, name="01.wav")

                # If the sampler is currently empty, seed pad 1 from the chopper source.
                if chopper_source_buf is not None and len(audio.get_sampler_buffers()) == 0:
                    pads = chopper_ui.build_pad_bank()
                    audio.set_sampler_buffers(pads)
                    sampler_ui.set_waveforms(audio.get_sampler_buffers())

            if key == ord("4"):
                mode = 4
                reset_hands()

            if key == ord("9"):
                prev_mode = mode
                mode = 9
                reset_hands()
                settings_ui = SettingsOverlay(prefs)

            if key == ord(" "):
                audio.toggle_play()

            if key == ord("w"):
                sampler_ui.show_waveforms = not sampler_ui.show_waveforms

            if key == ord("r") and mode == 3:
                chopper_ui.reset_markers()
                pads = chopper_ui.build_pad_bank()
                audio.set_sampler_buffers(pads)
                sampler_ui.set_waveforms(audio.get_sampler_buffers())

            # Looper shortcuts (optional)
            if mode == 4:
                if key == ord("t"):
                    audio.looper_toggle_record()
                if key == ord("p"):
                    audio.looper_toggle_play()
                if key == ord("c"):
                    audio.looper_clear()
                if key == ord("b"):
                    _, cur_bars, _, _ = audio.get_looper_state()
                    cycle = [1, 2, 4, 8, 16]
                    try:
                        i = cycle.index(int(cur_bars))
                        new_bars = cycle[(i + 1) % len(cycle)]
                    except ValueError:
                        new_bars = 4
                    audio.looper_set_bars(new_bars)

            if key == 82 or key == ord("i"):  # up arrow sometimes 82 in OpenCV
                audio.add_bpm(+1.0)
            if key == 84 or key == ord("k"):  # down arrow sometimes 84
                audio.add_bpm(-1.0)

            # also support +/- for bpm
            if key == ord("="):
                audio.add_bpm(+1.0)
            if key == ord("-"):
                audio.add_bpm(-1.0)

    finally:
        # try:
        #     # printer.stop()
        # except Exception:
        #     pass
        hands.close()
        audio.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()