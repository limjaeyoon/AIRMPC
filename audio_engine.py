# audio_engine.py
# AIRMPC (Python): audio-thread master clock + sampler + drums
#
# This version is API-compatible with main.py in cam6/cam7:
#   AudioEnginePoly(
#       sampler_paths=..., drum_paths=..., sample_rate=..., out_channels=...,
#       blocksize=..., latency=..., master_gain=..., max_voices=...
#   )
# and provides:
#   trigger_sampler(pad_idx), trigger_drum(name),
#   set_sequencer_pattern(pattern, lane_names),
#   set_bpm/add_bpm, set_playing/toggle_play,
#   get_transport_state() -> (bpm, playing, playhead_step),
#   get_sampler_play_state() -> (playing_pad, playing_prog),
#   get_sampler_buffers()/set_sampler_buffers(),
#   close()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import math
import threading
import queue

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

import wave


BEATS_PER_BAR = 4  # 4/4
DEFAULT_STEPS_PER_BAR = 16


def _to_2d_float32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    x = x.astype(np.float32, copy=False)
    # If integer PCM, normalize (soundfile already returns float if asked)
    if x.dtype.kind in ("i", "u"):
        # Not expected here because we cast above, but keep safe.
        mx = np.max(np.abs(x))
        if mx > 0:
            x = x / mx
    return x


def _resample_linear(buf: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return buf
    if buf.size == 0:
        return buf
    src_sr = int(src_sr)
    dst_sr = int(dst_sr)
    n = int(buf.shape[0])
    new_n = max(1, int(round(n * (dst_sr / float(src_sr)))))
    # Linear interpolation per channel
    t_old = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    t_new = np.linspace(0.0, 1.0, new_n, endpoint=False, dtype=np.float32)
    out = np.empty((new_n, buf.shape[1]), dtype=np.float32)
    for ch in range(buf.shape[1]):
        out[:, ch] = np.interp(t_new, t_old, buf[:, ch]).astype(np.float32, copy=False)
    return out


def _edge_fade(buf: np.ndarray, n_fade: int) -> np.ndarray:
    """Apply a short fade-in/out to reduce clicks at boundaries."""
    if buf is None:
        return buf
    buf = np.asarray(buf, dtype=np.float32)
    n = int(buf.shape[0])
    if n <= 2 or n_fade <= 0:
        return buf
    n_fade = int(min(n_fade, n // 2))
    if n_fade <= 0:
        return buf
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)[:, None]
    buf[:n_fade] *= ramp
    buf[-n_fade:] *= ramp[::-1]
    return buf


def _load_wav(path: Union[str, Path], target_sr: int) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    if sf is not None:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        buf = _to_2d_float32(data)
        buf = _resample_linear(buf, int(sr), int(target_sr))
        return buf

    # Fallback: Python wave (PCM only)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nchan = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported PCM sample width: {sampwidth} bytes")

    x = x.reshape(-1, nchan)
    buf = _to_2d_float32(x)
    buf = _resample_linear(buf, int(sr), int(target_sr))
    return buf


class _Voice:
    __slots__ = (
        "buf",
        "pos",
        "gain",
        "delay",
        "attack",
        "release",
        "releasing",
        "rel_left",
        "kind",
        "tag",
        "age",
    )

    def __init__(
        self,
        buf: np.ndarray,
        *,
        gain: float = 1.0,
        delay: int = 0,
        attack: int = 128,
        release: int = 256,
        kind: str = "drum",
        tag: Any = None,
        age: int = 0,
    ) -> None:
        self.buf = buf
        self.pos = 0
        self.gain = float(gain)
        self.delay = int(max(0, delay))
        self.attack = int(max(0, attack))
        self.release = int(max(0, release))
        self.releasing = False
        self.rel_left = self.release
        self.kind = str(kind)
        self.tag = tag
        self.age = int(age)


class AudioEnginePoly:
    def __init__(
        self,
        *,
        sampler_paths: Optional[List[Union[str, Path]]] = None,
        drum_paths: Optional[Dict[str, Union[str, Path]]] = None,
        sample_rate: int = 44100,
        out_channels: int = 2,
        blocksize: int = 256,
        latency: Union[str, float] = "low",
        master_gain: float = 0.9,
        max_voices: int = 48,
        device: Optional[int] = None,
        input_device: Optional[int] = None,
        in_channels: int = 1,
        monitor_enabled: bool = False,
        monitor_gain: float = 0.8,
        **_kwargs: Any,
    ) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not available. Install with: pip install sounddevice")

        self.sample_rate = int(sample_rate)
        self.out_channels = int(max(1, out_channels))
        self.blocksize = int(max(32, blocksize))
        self.latency = latency
        self.master_gain = float(master_gain)
        self.max_voices = int(max(4, max_voices))

        self._lock = threading.Lock()

        # --- input monitoring / interface passthrough (mono -> stereo)
        self.input_device = int(input_device) if input_device is not None else None
        self.in_channels = int(max(1, in_channels))
        self._monitor_enabled = bool(monitor_enabled)
        self._monitor_gain = float(monitor_gain)

        self._in_stream = None
        self._input_ok = False

        # Ring buffer for input monitoring (mono). We write in the input callback
        # and read (pop) in the output callback.
        self._rb_lock = threading.Lock()
        self._rb = None
        self._rb_len = 0
        self._rb_r = 0
        self._rb_w = 0
        self._rb_avail = 0

        # --- transport state (owned by audio thread for tight timing)
        self._bpm = 120.0
        self._playing = False
        self._steps_per_bar = DEFAULT_STEPS_PER_BAR
        self._playhead_step: Optional[int] = None

        self._transport_samples = 0  # counts only while playing
        self._next_step_sample = 0
        self._step_index = 0

        
        # --- metronome (global click)
        # Kept post-looper so it is not recorded into loops by default (Ableton-like).
        self._metro_enabled: bool = False
        self._metro_gain: float = 0.35
        self._metro_next_sample: int = 0  # transport-sample index for next click (beat grid)
        self._metro_click = self._make_metro_click(self.sample_rate, self.out_channels)

        # UI state
        self._ui_sampler_pad: Optional[int] = None
        self._ui_sampler_prog: Optional[float] = None

        # underflow count
        self._xruns = 0

        # --- buffers
        self.sampler_bufs: List[np.ndarray] = []
        self._drum_bufs: Dict[str, np.ndarray] = {}

        if sampler_paths:
            self.sampler_bufs = self._load_sampler_bank(sampler_paths)
        if drum_paths:
            self._drum_bufs = self._load_drums(drum_paths)

        # --- sequencer pattern
        self._seq_pattern: Optional[np.ndarray] = None  # bool [lanes, steps]
        self._seq_lanes: List[str] = []

        # --- trigger queue (main thread -> audio thread)
        self._q: "queue.SimpleQueue[Tuple[str, Any]]" = queue.SimpleQueue()

        # --- voices
        self._voices: List[_Voice] = []
        self._age_counter = 0
        self._sampler_voice: Optional[_Voice] = None  # monophonic sampler

        # --- looper (internal bus)
        # AIRMPC vNext: start with an "internal" looper that records the engine's
        # own audio (post-voice mix, pre-master gain), then loops it back.
        # This avoids a duplex (input+output) stream refactor and keeps timing tight.
        #
        # State machine:
        #   EMPTY -> ARMED -> RECORDING -> PLAYING
        #   PLAYING -> STOPPED (pause) -> PLAYING
        #   * CLEAR returns to EMPTY.
        self._loop_state: str = "EMPTY"
        self._loop_buf: Optional[np.ndarray] = None
        self._loop_len: int = 0
        self._loop_bars: int = 4
        self._loop_gain: float = 1.0
        self._loop_rec_gain: float = 1.0

        # Frozen loop timing (captured when arming record).
        self._loop_steps_per_bar: int = DEFAULT_STEPS_PER_BAR
        self._loop_samples_per_step: int = 0
        self._loop_bar_samples: int = 0

        # Quantized record start (sample index on transport timeline)
        self._loop_start_sample: Optional[int] = None
        self._loop_record_pos: int = 0

        # Playback head is advanced sample-accurately inside the audio callback.
        # It is reset when transport rewinds (SPACE behavior).
        self._loop_playhead: int = 0

        # UI state (read by main thread)
        self._ui_loop_state: str = "EMPTY"
        self._ui_loop_rec_prog: Optional[float] = None
        self._ui_loop_play_prog: Optional[float] = None

        # stream
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.blocksize,
            channels=self.out_channels,
            dtype="float32",
            device=device,
            latency=self.latency,
            callback=self._callback,
        )
        self._stream.start()

        # Optional interface input passthrough (monitored signal)
        self._setup_input_stream()

    # -------------------- Loading --------------------

    def _prep_buf(self, buf: np.ndarray) -> np.ndarray:
        buf = _to_2d_float32(buf)
        # ensure at least out_channels by duplication/truncation
        ch = int(buf.shape[1])
        if ch < self.out_channels:
            # duplicate last channel
            extra = [buf[:, [-1]] for _ in range(self.out_channels - ch)]
            buf = np.concatenate([buf] + extra, axis=1)
        elif ch > self.out_channels:
            buf = buf[:, : self.out_channels]
        # short edge fade to reduce clicks (important for chops)
        buf = _edge_fade(buf, n_fade=96)
        return buf

    def _load_sampler_bank(self, paths: List[Union[str, Path]]) -> List[np.ndarray]:
        bufs: List[np.ndarray] = []
        for p in paths:
            try:
                b = _load_wav(p, self.sample_rate)
                b = self._prep_buf(b)
            except Exception:
                b = np.zeros((1, self.out_channels), dtype=np.float32)
            bufs.append(b)
        return bufs

    def _load_drums(self, drum_paths: Dict[str, Union[str, Path]]) -> Dict[str, np.ndarray]:
        m: Dict[str, np.ndarray] = {}
        for name, p in drum_paths.items():
            try:
                b = _load_wav(p, self.sample_rate)
                b = self._prep_buf(b)
            except Exception:
                b = np.zeros((1, self.out_channels), dtype=np.float32)
            m[str(name)] = b
        return m


    # -------------------- Input monitoring --------------------

    def set_monitor(self, enabled: bool, gain: Optional[float] = None) -> None:
        """Enable/disable monitoring of the selected input device.

        Monitoring mixes the interface input (mono) into the output after the looper stage,
        so the looper never self-records the monitored signal.
        """
        with self._lock:
            self._monitor_enabled = bool(enabled)
            if gain is not None:
                self._monitor_gain = float(gain)

    def get_monitor_state(self) -> Tuple[bool, float]:
        with self._lock:
            return bool(self._monitor_enabled), float(self._monitor_gain)

    def get_input_ok(self) -> bool:
        """True if the input stream started successfully."""
        return bool(getattr(self, "_input_ok", False))

    def _setup_input_stream(self) -> None:
        """Start an InputStream for interface passthrough (if input_device is set)."""
        if sd is None:
            self._input_ok = False
            return
        if self.input_device is None:
            self._input_ok = False
            return

        # 2 seconds of mono audio. On overflow, drop the oldest samples.
        self._rb_len = int(max(256, self.sample_rate * 2))
        self._rb = np.zeros((self._rb_len,), dtype=np.float32)
        self._rb_r = 0
        self._rb_w = 0
        self._rb_avail = 0

        try:
            self._in_stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=self.in_channels,
                dtype="float32",
                device=int(self.input_device),
                latency=self.latency,
                callback=self._in_callback,
            )
            self._in_stream.start()
            self._input_ok = True
        except Exception:
            self._input_ok = False
            self._in_stream = None

    def _in_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        # PortAudio callback thread: keep this very small.
        if self._rb is None or self._rb_len <= 0:
            return
        try:
            x = np.asarray(indata, dtype=np.float32)
            # Ensure mono
            if x.ndim == 2 and x.shape[1] > 1:
                x = x.mean(axis=1)
            elif x.ndim == 2:
                x = x[:, 0]
            x = np.clip(x, -1.0, 1.0)
        except Exception:
            return

        with self._rb_lock:
            self._rb_write_nolock(x)

    def _rb_write_nolock(self, x: np.ndarray) -> None:
        if self._rb is None:
            return
        n = int(x.shape[0])
        if n <= 0:
            return
        L = int(self._rb_len)

        # If we have more than the buffer length, keep only the last L samples.
        if n >= L:
            self._rb[:] = x[-L:]
            self._rb_r = 0
            self._rb_w = 0
            self._rb_avail = L
            return

        # Drop-oldest policy if overflow would occur.
        overflow = max(0, (self._rb_avail + n) - L)
        if overflow > 0:
            self._rb_r = int((self._rb_r + overflow) % L)
            self._rb_avail = int(max(0, self._rb_avail - overflow))

        w = int(self._rb_w)
        first = min(n, L - w)
        self._rb[w:w + first] = x[:first]
        if first < n:
            self._rb[0:n - first] = x[first:]
        self._rb_w = int((w + n) % L)
        self._rb_avail = int(min(L, self._rb_avail + n))

    def _rb_read(self, frames: int) -> np.ndarray:
        """Pop up to 'frames' mono samples; pad with zeros if needed."""
        if self._rb is None or self._rb_len <= 0:
            return np.zeros((frames,), dtype=np.float32)

        out_m = np.zeros((frames,), dtype=np.float32)
        n = int(frames)

        with self._rb_lock:
            take = min(n, int(self._rb_avail))
            if take <= 0:
                return out_m

            r = int(self._rb_r)
            L = int(self._rb_len)
            first = min(take, L - r)
            out_m[:first] = self._rb[r:r + first]
            if first < take:
                out_m[first:take] = self._rb[0:take - first]

            self._rb_r = int((r + take) % L)
            self._rb_avail = int(self._rb_avail - take)

        return out_m

    
    def _make_metro_click(self, sr: int, out_ch: int) -> np.ndarray:
        """Generate a short percussive click (float32) for the metronome."""
        sr = int(max(8000, sr))
        n = int(sr * 0.018)  # ~18ms
        t = np.arange(n, dtype=np.float32) / float(sr)
        # 1.5 kHz sine burst with exponential decay
        env = np.exp(-t * 160.0).astype(np.float32)
        sig = (np.sin(2.0 * np.pi * 1500.0 * t).astype(np.float32) * env)
        # soften attack a bit
        if n >= 16:
            sig[:16] *= np.linspace(0.0, 1.0, 16, dtype=np.float32)
        sig = sig.astype(np.float32)
        if out_ch <= 1:
            return sig.reshape(-1, 1)
        return np.repeat(sig.reshape(-1, 1), out_ch, axis=1)

    def set_metronome(self, enabled: bool) -> None:
        with self._lock:
            self._metro_enabled = bool(enabled)

    def toggle_metronome(self) -> None:
        with self._lock:
            self._metro_enabled = not bool(self._metro_enabled)

    def set_metronome_gain(self, gain: float) -> None:
        with self._lock:
            self._metro_gain = float(max(0.0, min(2.0, gain)))

    def get_metronome_state(self) -> Tuple[bool, float]:
        with self._lock:
            return bool(self._metro_enabled), float(self._metro_gain)

    # -------------------- Public API --------------------

    def close(self) -> None:
        self.stop()

    def stop(self) -> None:
        # Stop input monitoring stream first (if any)
        try:
            if getattr(self, "_in_stream", None) is not None:
                try:
                    self._in_stream.stop()
                finally:
                    self._in_stream.close()
        except Exception:
            pass
        finally:
            self._in_stream = None
            self._input_ok = False
            try:
                with self._rb_lock:
                    self._rb = None
                    self._rb_len = 0
                    self._rb_r = 0
                    self._rb_w = 0
                    self._rb_avail = 0
            except Exception:
                pass
        try:
            if getattr(self, "_stream", None) is not None:
                try:
                    self._stream.stop()
                finally:
                    self._stream.close()
        finally:
            self._voices.clear()
            self._sampler_voice = None
            self._loop_state = "EMPTY"
            self._loop_buf = None
            self._loop_len = 0
            self._loop_start_sample = None
            self._loop_record_pos = 0
            self._loop_playhead = 0

    def set_bpm(self, bpm: float) -> None:
        with self._lock:
            self._bpm = float(max(30.0, min(300.0, bpm)))

    def add_bpm(self, delta: float) -> None:
        with self._lock:
            self._bpm = float(max(30.0, min(300.0, self._bpm + float(delta))))

    def set_playing(self, playing: bool) -> None:
        with self._lock:
            playing = bool(playing)
            if playing and not self._playing:
                # Align next step to "now" (i.e., start at the top of the current callback block).
                self._next_step_sample = self._transport_samples
                self._playhead_step = int(self._step_index % self._steps_per_bar)
            if not playing and self._playhead_step is None:
                # Keep a stable playhead for the UI (avoid None crashes in overlays)
                self._playhead_step = int(self._step_index % self._steps_per_bar)
            self._playing = playing

    def toggle_play(self) -> None:
        """Toggle transport play state.

        AIRMPC behavior: SPACE acts like Stop/Start-from-beginning.
        - Stop: rewinds transport to step 0.
        - Start: begins from step 0.
        """
        with self._lock:
            if self._playing:
                # Stop + rewind
                self._playing = False
                self._transport_samples = 0
                self._next_step_sample = 0
                self._step_index = 0
                self._playhead_step = 0

                # metronome follows transport rewind
                self._metro_next_sample = 0

                # looper follows transport rewind
                self._loop_playhead = 0
            else:
                # Start from beginning
                self._transport_samples = 0
                self._next_step_sample = 0
                self._step_index = 0
                self._playhead_step = 0
                self._playing = True

                # metronome follows transport rewind
                self._metro_next_sample = 0

                # looper follows transport rewind
                self._loop_playhead = 0

    def get_transport_state(self) -> Tuple[float, bool, int]:
        with self._lock:
            bpm = float(self._bpm)
            playing = bool(self._playing)
            # Always return an int step to keep UI code safe.
            step = int(self._playhead_step) if self._playhead_step is not None else int(self._step_index % self._steps_per_bar)
            return bpm, playing, step

    def get_sampler_play_state(self) -> Tuple[Optional[int], Optional[float]]:
        with self._lock:
            return self._ui_sampler_pad, self._ui_sampler_prog

    def get_looper_state(self) -> Tuple[str, int, Optional[float], Optional[float]]:
        """Return (state, bars, record_progress, play_progress) for UI."""
        with self._lock:
            return (
                str(self._ui_loop_state),
                int(self._loop_bars),
                self._ui_loop_rec_prog,
                self._ui_loop_play_prog,
            )

    def looper_set_bars(self, bars: int) -> None:
        bars = int(max(1, min(32, bars)))
        with self._lock:
            self._loop_bars = bars

    def looper_toggle_record(self, bars: Optional[int] = None) -> None:
        """Arms a new recording (EMPTY/STOPPED/PLAYING) or stops an active recording.

        Current MVP behavior:
        - If currently RECORDING -> stop early and begin PLAYING.
        - Otherwise -> arm a new recording of `bars` (default: current loop_bars).
          Arming clears any existing loop buffer.
        """
        # Pre-allocate the loop buffer on the main thread to avoid allocations in the audio callback.
        with self._lock:
            bpm = float(self._bpm)
            steps_per_bar = int(self._steps_per_bar)
            bars_eff = int(bars) if bars is not None else int(self._loop_bars)
            bars_eff = int(max(1, min(32, bars_eff)))
            samples_per_step = int(self._samples_per_step(bpm))
            bar_samples = int(samples_per_step * steps_per_bar)
            loop_len = int(max(1, bar_samples * bars_eff))

        buf = np.zeros((loop_len, self.out_channels), dtype=np.float32)
        payload = {
            "bars": bars_eff,
            "loop_len": loop_len,
            "steps_per_bar": steps_per_bar,
            "samples_per_step": samples_per_step,
            "bar_samples": bar_samples,
            "buf": buf,
        }
        self._q.put(("looper", ("toggle_record", payload)))

    def looper_toggle_play(self) -> None:
        """Pause/resume loop playback (does not clear the buffer)."""
        self._q.put(("looper", ("toggle_play", None)))

    def looper_clear(self) -> None:
        self._q.put(("looper", ("clear", None)))

    def get_sampler_buffers(self) -> List[np.ndarray]:
        return list(self.sampler_bufs)

    def set_sampler_buffers(self, pads: List[np.ndarray]) -> None:
        # accepts up to 16 pads; normalize channel count and fades
        out: List[np.ndarray] = []
        for b in pads:
            out.append(self._prep_buf(np.asarray(b, dtype=np.float32)))
        self.sampler_bufs = out

    def trigger_sampler(self, pad_idx: int, gain: float = 1.0) -> None:
        self._q.put(("sampler", (int(pad_idx), float(gain))))

    def trigger_drum(self, name: str, gain: float = 1.0) -> None:
        self._q.put(("drum", (str(name), float(gain))))

    def set_sequencer_pattern(self, pattern: List[List[bool]], lane_names: List[str]) -> None:
        # pattern: lanes x steps
        pat = np.asarray(pattern, dtype=bool)
        if pat.ndim != 2:
            return
        with self._lock:
            self._seq_pattern = pat
            self._seq_lanes = [str(x) for x in lane_names]
            self._steps_per_bar = int(pat.shape[1]) if pat.shape[1] > 0 else DEFAULT_STEPS_PER_BAR
            if self._steps_per_bar <= 0:
                self._steps_per_bar = DEFAULT_STEPS_PER_BAR

    # -------------------- Internal helpers --------------------

    def _samples_per_step(self, bpm: float) -> int:
        bpm = float(max(30.0, bpm))
        sec_per_bar = (BEATS_PER_BAR * 60.0) / bpm
        sec_per_step = sec_per_bar / float(self._steps_per_bar)
        return max(1, int(round(self.sample_rate * sec_per_step)))

    def _spawn_voice(
        self,
        buf: np.ndarray,
        *,
        delay: int = 0,
        gain: float = 1.0,
        kind: str = "drum",
        tag: Any = None,
        attack: int = 128,
        release: int = 256,
    ) -> _Voice:
        self._age_counter += 1
        v = _Voice(
            buf,
            gain=gain,
            delay=delay,
            attack=attack,
            release=release,
            kind=kind,
            tag=tag,
            age=self._age_counter,
        )
        # voice cap: drop oldest non-sampler first
        if len(self._voices) >= self.max_voices:
            # drop the oldest drum voice
            oldest_i = None
            oldest_age = 1e18
            for i, vv in enumerate(self._voices):
                if vv.kind == "sampler":
                    continue
                if vv.age < oldest_age:
                    oldest_age = vv.age
                    oldest_i = i
            if oldest_i is None and self._voices:
                oldest_i = 0
            if oldest_i is not None:
                self._voices.pop(oldest_i)

        self._voices.append(v)
        return v

    # -------------------- Audio callback --------------------

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        # status handling
        try:
            if getattr(status, "output_underflow", False):
                self._xruns += 1
        except Exception:
            pass

        out = np.zeros((frames, self.out_channels), dtype=np.float32)

        # snapshot transport values (avoid holding lock inside callback longer than needed)
        with self._lock:
            bpm = float(self._bpm)
            playing = bool(self._playing)
            pat = self._seq_pattern
            lanes = list(self._seq_lanes)
            steps_per_bar = int(self._steps_per_bar)
            monitor_enabled = bool(self._monitor_enabled)
            monitor_gain = float(self._monitor_gain)
        self._steps_per_bar = steps_per_bar  # keep consistent

        # 1) handle queued triggers
        while True:
            try:
                kind, payload = self._q.get_nowait()
            except Exception:
                break

            if kind == "sampler":
                pad_idx, gain = payload
                pad_idx = int(pad_idx)
                if 0 <= pad_idx < len(self.sampler_bufs):
                    buf = self.sampler_bufs[pad_idx]
                else:
                    buf = np.zeros((1, self.out_channels), dtype=np.float32)

                # monophonic choke: fade out previous sampler voice
                if self._sampler_voice is not None:
                    self._sampler_voice.releasing = True
                    self._sampler_voice.rel_left = self._sampler_voice.release

                v = self._spawn_voice(
                    buf,
                    delay=0,
                    gain=gain,
                    kind="sampler",
                    tag=pad_idx,
                    attack=128,
                    release=384,
                )
                self._sampler_voice = v

            elif kind == "drum":
                name, gain = payload
                buf = self._drum_bufs.get(str(name), None)
                if buf is None:
                    continue
                self._spawn_voice(buf, delay=0, gain=gain, kind="drum", tag=str(name), attack=16, release=64)

            elif kind == "looper":
                action, data = payload

                if action == "clear":
                    self._loop_state = "EMPTY"
                    self._loop_buf = None
                    self._loop_len = 0
                    self._loop_start_sample = None
                    self._loop_record_pos = 0
                    self._loop_playhead = 0

                elif action == "toggle_play":
                    if self._loop_state == "PLAYING":
                        self._loop_state = "STOPPED"
                    elif self._loop_state == "STOPPED":
                        self._loop_state = "PLAYING"

                elif action == "toggle_record":
                    # If recording, stop early and start playback.
                    if self._loop_state == "RECORDING":
                        # Trim to whole bars (>= 1 bar), then fade edges.
                        bar_samples = int(max(1, self._loop_bar_samples))
                        if self._loop_buf is not None and self._loop_len > 0:
                            new_len = int(max(bar_samples, (self._loop_record_pos // bar_samples) * bar_samples))
                            new_len = int(min(new_len, self._loop_len))
                            if new_len != self._loop_len:
                                self._loop_buf = self._loop_buf[:new_len].copy()
                                self._loop_len = int(new_len)
                                self._loop_bars = int(max(1, new_len // bar_samples))
                            self._loop_buf = _edge_fade(self._loop_buf, n_fade=128)
                            self._loop_playhead = 0
                            self._loop_state = "PLAYING"
                        else:
                            self._loop_state = "EMPTY"

                    else:
                        # Arm a new loop. This clears any existing buffer.
                        try:
                            bars_eff = int(data.get("bars", self._loop_bars))
                            loop_len = int(data.get("loop_len", 0))
                            steps_per_bar_l = int(data.get("steps_per_bar", steps_per_bar))
                            samples_per_step_l = int(data.get("samples_per_step", 0))
                            bar_samples_l = int(data.get("bar_samples", 0))
                            buf = data.get("buf", None)
                        except Exception:
                            bars_eff, loop_len, steps_per_bar_l, samples_per_step_l, bar_samples_l, buf = (self._loop_bars, 0, steps_per_bar, 0, 0, None)

                        if buf is None or loop_len <= 0:
                            continue

                        self._loop_bars = int(max(1, min(32, bars_eff)))
                        self._loop_len = int(loop_len)
                        self._loop_buf = np.asarray(buf, dtype=np.float32)
                        self._loop_start_sample = None
                        self._loop_record_pos = 0
                        self._loop_playhead = 0

                        # Freeze timing for this loop.
                        self._loop_steps_per_bar = int(steps_per_bar_l)
                        self._loop_samples_per_step = int(samples_per_step_l)
                        self._loop_bar_samples = int(max(1, bar_samples_l))

                        self._loop_state = "ARMED"

        # 2) sequencer scheduling (sample-accurate)
        if playing and pat is not None and pat.size > 0:
            samples_per_step = self._samples_per_step(bpm)
            # schedule any steps that occur inside this block
            block_start = self._transport_samples
            block_end = self._transport_samples + frames

            while self._next_step_sample < block_end:
                offset = int(self._next_step_sample - block_start)
                step_in_bar = int(self._step_index % steps_per_bar)

                # trigger drums for this step
                try:
                    for lane_i in range(min(pat.shape[0], len(lanes))):
                        if bool(pat[lane_i, step_in_bar]):
                            name = lanes[lane_i]
                            buf = self._drum_bufs.get(name, None)
                            if buf is not None:
                                self._spawn_voice(buf, delay=offset, gain=1.0, kind="drum", tag=name, attack=16, release=64)
                except Exception:
                    pass

                # advance step
                self._step_index += 1
                self._next_step_sample += samples_per_step

            # update playhead for UI
            with self._lock:
                self._playhead_step = int(self._step_index % steps_per_bar)

        # 3) render voices
        still: List[_Voice] = []
        sampler_pad: Optional[int] = None
        sampler_prog: Optional[float] = None

        for v in self._voices:
            if v.delay > 0:
                d = min(v.delay, frames)
                v.delay -= d
                # nothing to render for the delayed part yet
                if v.delay > 0:
                    still.append(v)
                    continue

                # when delay ends inside block, start at that offset
                start = d
            else:
                start = 0

            buf = v.buf
            n = int(buf.shape[0])
            if v.pos >= n:
                continue

            # compute how much we can render
            n_avail = min(frames - start, n - v.pos)
            if n_avail <= 0:
                still.append(v)
                continue

            seg = buf[v.pos : v.pos + n_avail]

            # envelope
            env = np.ones((n_avail,), dtype=np.float32)
            if v.attack > 0 and v.pos < v.attack:
                # ramp from current pos to attack end
                a0 = v.pos
                a1 = min(v.attack, v.pos + n_avail)
                if a1 > a0:
                    ramp = np.linspace(a0 / float(v.attack), (a1) / float(v.attack), a1 - a0, endpoint=False, dtype=np.float32)
                    env[: a1 - a0] *= ramp

            if v.releasing:
                # fade out from rel_left -> 0
                r = int(v.rel_left)
                if v.release > 0:
                    # scale for this block portion
                    # env *= r/release, linearly decreasing
                    fade = (np.linspace(r, max(0, r - n_avail), n_avail, endpoint=False, dtype=np.float32) / float(v.release))
                    fade = np.clip(fade, 0.0, 1.0)
                    env *= fade
                    v.rel_left = r - n_avail
                else:
                    v.rel_left = 0

            out[start : start + n_avail] += seg * (env[:, None] * float(v.gain))

            v.pos += n_avail

            # sampler UI
            if v.kind == "sampler" and self._sampler_voice is v:
                sampler_pad = int(v.tag) if v.tag is not None else None
                sampler_prog = float(v.pos) / float(max(1, n))

            # keep voice?
            if v.pos < n and (not v.releasing or v.rel_left > 0):
                still.append(v)
            else:
                # voice ended
                if v is self._sampler_voice:
                    self._sampler_voice = None

        self._voices = still

        # Apply master gain (this is the "dry" bus used for looper recording).
        out *= float(self.master_gain)

        # Read input ring buffer once per block (used for BOTH looper recording and monitoring).
        # This always drains the buffer, so toggling monitoring won't "replay" stale input.
        if self._rb is not None and self._rb_len > 0:
            mon = self._rb_read(frames)  # mono, shape=(frames,)
        else:
            mon = np.zeros((frames,), dtype=np.float32)

        # -------- looper (internal bus) --------
        # We record from the dry bus *before* adding loop playback to avoid the
        # loop self-recording.
        block_start = int(self._transport_samples)
        block_end = int(self._transport_samples + frames)

        loop_state = self._loop_state
        loop_buf = self._loop_buf
        loop_len = int(self._loop_len)
        loop_start = self._loop_start_sample
        loop_rec_pos = int(self._loop_record_pos)
        loop_rec_prog: Optional[float] = None
        loop_play_prog: Optional[float] = None

        # (A) If armed, start on the next loop boundary (length quantization).
        if loop_state == "ARMED" and loop_buf is not None and loop_len > 0:
            if playing:
                # Next multiple of loop_len in transport samples
                start_sample = int(((block_start + loop_len - 1) // loop_len) * loop_len)
                if start_sample < block_end:
                    self._loop_state = "RECORDING"
                    self._loop_start_sample = int(start_sample)
                    self._loop_record_pos = 0
                    loop_state = "RECORDING"
                    loop_start = int(start_sample)
                    loop_rec_pos = 0

        # (B) Recording
        if loop_state == "RECORDING" and loop_buf is not None and loop_len > 0 and loop_start is not None:
            start = int(loop_start)
            end = int(loop_start + loop_len)

            # Overlap of this audio block with the recording window.
            rec_a = max(block_start, start)
            rec_b = min(block_end, end)

            if rec_b > rec_a:
                in_off = int(rec_a - block_start)
                # Record position implied by global time (robust to partial blocks)
                rec_off = int(rec_a - start)
                n = int(rec_b - rec_a)
                # Safety clip
                if rec_off < 0:
                    in_off += -rec_off
                    n -= -rec_off
                    rec_off = 0
                if rec_off + n > loop_len:
                    n = max(0, loop_len - rec_off)
                if n > 0:
                    # Write internal bus
                    loop_buf[rec_off : rec_off + n] = out[in_off : in_off + n] * float(self._loop_rec_gain)
                    # Add live input (mono->stereo) into recorded loop (pre-loop playback)
                    # NOTE: `mon` is drained once per block above.
                    if mon is not None and mon.shape[0] >= (in_off + n):
                        x = (mon[in_off : in_off + n] * float(self._loop_rec_gain)).astype(np.float32, copy=False)
                        loop_buf[rec_off : rec_off + n, 0] += x
                        if self.out_channels > 1:
                            loop_buf[rec_off : rec_off + n, 1] += x
                        if self.out_channels > 2:
                            loop_buf[rec_off : rec_off + n, 2:] += x[:, None]

                loop_rec_pos = max(loop_rec_pos, rec_off + n)
                self._loop_record_pos = int(loop_rec_pos)
                loop_rec_prog = float(loop_rec_pos) / float(loop_len)

            # If recording finished (or we've passed the end), finalize and enable playback.
            if block_end >= end:
                # Edge fade to reduce wrap clicks.
                self._loop_buf = _edge_fade(loop_buf, n_fade=128)
                self._loop_state = "PLAYING"
                loop_state = "PLAYING"
                loop_rec_prog = None

        # (C) Playback
        if loop_state == "PLAYING" and playing and self._loop_buf is not None and loop_len > 0 and self._loop_start_sample is not None:
            # Start playing from record end. If the record ended inside this block,
            # only play the tail portion of the block.
            start = int(self._loop_start_sample)
            end = int(start + loop_len)
            play_from = 0
            if block_start < end < block_end:
                play_from = int(end - block_start)
            elif block_end <= end:
                play_from = frames  # still recording throughout this block

            if play_from < frames:
                # Loop index at the start of the block.
                idx0 = int((block_start - start) % loop_len)
                # Offset for play_from
                idx0 = int((idx0 + play_from) % loop_len)

                n = int(frames - play_from)
                # Add with wrap
                first = min(n, loop_len - idx0)
                out[play_from : play_from + first] += self._loop_buf[idx0 : idx0 + first] * float(self._loop_gain)
                if first < n:
                    rem = n - first
                    out[play_from + first :] += self._loop_buf[:rem] * float(self._loop_gain)

                loop_play_prog = float(idx0) / float(loop_len)

        # Update UI looper state.
        with self._lock:
            self._ui_loop_state = str(self._loop_state)
            self._ui_loop_rec_prog = loop_rec_prog
            self._ui_loop_play_prog = loop_play_prog
        # monitor input -> mix into output (post-looper, so loop playback does not self-record)
        # (ring buffer already drained into `mon` above)
        if monitor_enabled and mon is not None and mon.shape[0] == frames:
            g = float(monitor_gain)
            if self.out_channels == 1:
                out[:, 0] += g * mon
            else:
                out[:, 0] += g * mon
                out[:, 1] += g * mon
                if self.out_channels > 2:
                    out[:, 2:] += (g * mon)[:, None]

        # metronome click (global, post-looper so it is not recorded into loops)
        metro_enabled = False
        metro_gain = 0.0
        metro_click = None
        with self._lock:
            metro_enabled = bool(self._metro_enabled)
            metro_gain = float(self._metro_gain)
            metro_click = self._metro_click

        if metro_enabled and playing and metro_click is not None and metro_click.size > 0:
            # schedule on beat grid: every 1/4 note
            samples_per_beat = int(max(1, round(self.sample_rate * 60.0 / float(max(1e-6, bpm)))))
            block_start_s = int(self._transport_samples)
            block_end_s = int(self._transport_samples + frames)
            # Ensure next click is within a sane range (handles bpm/sample-rate changes).
            if self._metro_next_sample < block_start_s - 8 * samples_per_beat:
                self._metro_next_sample = block_start_s

            while self._metro_next_sample < block_end_s:
                off = int(self._metro_next_sample - block_start_s)
                if 0 <= off < frames:
                    n = int(min(metro_click.shape[0], frames - off))
                    out[off : off + n] += (metro_click[:n] * float(metro_gain))
                self._metro_next_sample += samples_per_beat

        # clip + output
        np.clip(out, -1.0, 1.0, out=out)
        outdata[:] = out

        # UI sampler state
        with self._lock:
            self._ui_sampler_pad = sampler_pad
            self._ui_sampler_prog = sampler_prog

        # advance transport sample counter
        if playing:
            self._transport_samples += int(frames)