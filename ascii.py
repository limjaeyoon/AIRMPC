# ascii.py
from __future__ import annotations

import sys
import time
import threading
from typing import Any, Dict, List, Optional


def _ansi_clear() -> str:
    return "\x1b[2J\x1b[H"


def _ansi_hide_cursor() -> str:
    return "\x1b[?25l"


def _ansi_show_cursor() -> str:
    return "\x1b[?25h"


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _bar(x: Optional[float], lo: float, hi: float, width: int = 18) -> str:
    if x is None:
        return "[" + (" " * width) + "]"
    v = (x - lo) / (hi - lo) if hi > lo else 0.0
    v = _clamp(v, 0.0, 1.0)
    n = int(round(v * width))
    return "[" + ("#" * n) + (" " * (width - n)) + "]"


def _mode_name(mode: int) -> str:
    if mode == 0:
        return "CAM"
    if mode == 1:
        return "SAMPLER"
    if mode == 2:
        return "SEQUENCER"
    return f"MODE{mode}"


def _fmt(x: Optional[float], nd: int = 3) -> str:
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def _ascii_logo(title: str) -> str:
    # Keep it compact so it doesn't spam huge blocks.
    return (
        "┌──────────────────────────────────────────────────────────────┐\n"
        f"│ {title:<60}│\n"
        "│   _    ___ ____  __  ____   ____                             │\n"
        "│  / \\  |_ _|  _ \\|  \\/  _ \\ / ___|                            │\n"
        "│ / _ \\  | || |_) | |\\/| |_) | |                                │\n"
        "│/ ___ \\ | ||  _ <| |  |  __/| |___                             │\n"
        "│/_/   \\_\\___|_| \\_\\_|  |_|   \\____|                            │\n"
        "└──────────────────────────────────────────────────────────────┘\n"
    )


class AsciiPrinter:
    """
    Background terminal HUD.
    - Call start()
    - Call update({...}) frequently (e.g., every frame)
    - Call stop() on shutdown
    """
    def __init__(self, title: str = "AIRMPC - DEMO", interval_s: float = 0.15) -> None:
        self.title = str(title)
        self.interval_s = float(max(0.05, interval_s))
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {}
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self._enabled = True

        # If not a real TTY (some IDE consoles), ANSI clears can behave oddly.
        self._is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())

    def start(self) -> None:
        if self._th is not None:
            return
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            try:
                self._th.join(timeout=0.8)
            except Exception:
                pass
        self._th = None
        if self._is_tty:
            sys.stdout.write(_ansi_show_cursor())
            sys.stdout.flush()

    def enable(self, on: bool) -> None:
        self._enabled = bool(on)

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def _snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _render(self, st: Dict[str, Any]) -> str:
        # Top-level
        mode = int(st.get("mode", 0))
        bpm = st.get("bpm", None)
        playing = bool(st.get("playing", False))
        step = st.get("step", None)
        fps = st.get("fps", None)

        num_loaded = int(st.get("num_loaded", 0))
        drums_loaded = int(st.get("drums_loaded", 0))
        last_trigger = st.get("last_trigger", None)
        last_trigger_age = st.get("last_trigger_age", None)

        # Pattern density (optional)
        pattern_density = st.get("pattern_density", None)

        lines: List[str] = []
        lines.append(_ascii_logo(self.title))

        # Status row
        lines.append(
            f"MODE: {_mode_name(mode):<9} | "
            f"BPM: {('-' if bpm is None else f'{float(bpm):.0f}'):<4} | "
            f"{'PLAY' if playing else 'STOP':<4} | "
            f"STEP: {('-' if step is None else f'{int(step):02d}'):<2} | "
            f"FPS: {('-' if fps is None else f'{float(fps):.0f}'):<3}"
        )
        lines.append(
            f"SAMPLER: {num_loaded:02d}/16 loaded | "
            f"DRUMS: {drums_loaded:02d}/5 loaded | "
            f"PATTERN: {('-' if pattern_density is None else f'{pattern_density:.0f}%'):>4}"
        )

        # Trigger info
        lt = "-" if last_trigger is None else str(last_trigger)
        lta = "-" if last_trigger_age is None else f"{float(last_trigger_age):.2f}s"
        lines.append(f"LAST TRIGGER: {lt:<8} | age: {lta:<6}")

        # Hands
        hands: List[Dict[str, Any]] = st.get("hands", []) or []
        lines.append("┌────────────────────────── HANDS ──────────────────────────┐")
        if not hands:
            lines.append("│ (no hand data yet)                                         │")
        else:
            for h in hands:
                hid = h.get("id", "?")
                label = str(h.get("label", "-"))
                state = str(h.get("state", "-"))
                armed = h.get("armed", None)
                held = h.get("held", None)

                target = h.get("target", None)
                pinch = h.get("pinch", None)
                delta = h.get("delta", None)
                speed = h.get("speed", None)
                fast = bool(h.get("fast", False))

                # Provide a bar for pinch ratio (smaller = tighter pinch)
                # These bounds are heuristic; they just make the bar readable.
                pbar = _bar(pinch, lo=0.15, hi=1.10, width=18)

                a = "-" if armed is None else str(armed)
                he = "-" if held is None else str(held)
                tar = "-" if target is None else str(int(target))

                # Keep lines within box width.
                lines.append(
                    f"│ H{hid} {label:<5} | {state:<6} | armed:{a:<3} held:{he:<3} | "
                    f"t:{tar:<3} | pinch:{_fmt(pinch,3):>6} {pbar} │"
                )
                lines.append(
                    f"│     delta:{_fmt(delta,3):>6} | speed:{_fmt(speed,1):>6} | "
                    f"{'FAST' if fast else '    '}                                         │"
                )
        lines.append("└───────────────────────────────────────────────────────────┘")

        # Controls / notes
        lines.append("Controls: 0=cam | 1=sampler | 2=sequencer | space=play/stop | w=waveforms | i/k or arrows=BPM | q=quit")
        lines.append("Tip: If pinch is too sensitive, increase PRESS_FRAC, increase PINCH_CLOSING_DELTA_TH, and/or raise PINCH_STABLE_FRAMES.")

        return "\n".join(lines) + "\n"

    def _loop(self) -> None:
        if self._is_tty:
            sys.stdout.write(_ansi_hide_cursor())
            sys.stdout.flush()

        while not self._stop.is_set():
            if self._enabled:
                st = self._snapshot()
                text = self._render(st)
                if self._is_tty:
                    sys.stdout.write(_ansi_clear())
                    sys.stdout.write(text)
                    sys.stdout.flush()
                else:
                    # Non-TTY fallback: print a single-line heartbeat
                    mode = int(st.get("mode", 0))
                    bpm = st.get("bpm", None)
                    playing = bool(st.get("playing", False))
                    step = st.get("step", None)
                    fps = st.get("fps", None)
                    sys.stdout.write(
                        f"[AIRMPC] mode={_mode_name(mode)} bpm={bpm} "
                        f"{'PLAY' if playing else 'STOP'} step={step} fps={fps}\n"
                    )
                    sys.stdout.flush()

            time.sleep(self.interval_s)

        if self._is_tty:
            sys.stdout.write(_ansi_show_cursor())
            sys.stdout.flush()
