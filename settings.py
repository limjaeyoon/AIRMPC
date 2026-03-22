# settings.py
# Minimal persisted settings for AIRMPC (audio I/O).

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None


SETTINGS_FILENAME = "settings.json"


@dataclass
class AudioPrefs:
    # PortAudio device indices (None = system default)
    input_device: Optional[int] = None
    output_device: Optional[int] = None

    # 0 = AUTO (use device default)
    sample_rate: int = 0

    # Buffer size in frames. 0 = AUTO (PortAudio default)
    # We keep the UI minimal: the common presets (128/512) plus AUTO.
    blocksize: int = 128

    # PortAudio latency hint
    latency: str = "low"  # "low" or "high"

    # Input monitoring (mix input into output)
    monitor_enabled: bool = False
    monitor_gain: float = 0.8


def _settings_path() -> Path:
    return Path(__file__).resolve().parent / SETTINGS_FILENAME


def load_audio_prefs() -> AudioPrefs:
    p = _settings_path()
    if not p.exists():
        return AudioPrefs()

    try:
        obj = json.loads(p.read_text())
    except Exception:
        return AudioPrefs()

    prefs = AudioPrefs()
    for k in asdict(prefs).keys():
        if k in obj:
            setattr(prefs, k, obj[k])
    # basic sanitation
    try:
        prefs.sample_rate = int(prefs.sample_rate) if int(prefs.sample_rate) >= 0 else 0
    except Exception:
        prefs.sample_rate = 0
    try:
        prefs.blocksize = int(prefs.blocksize) if int(prefs.blocksize) >= 0 else 0
    except Exception:
        prefs.blocksize = 0
    prefs.latency = "high" if str(prefs.latency).lower().startswith("h") else "low"
    prefs.monitor_enabled = bool(prefs.monitor_enabled)
    try:
        prefs.monitor_gain = float(prefs.monitor_gain)
    except Exception:
        prefs.monitor_gain = 0.8
    prefs.monitor_gain = float(max(0.0, min(2.0, prefs.monitor_gain)))
    return prefs


def save_audio_prefs(prefs: AudioPrefs) -> None:
    p = _settings_path()
    try:
        p.write_text(json.dumps(asdict(prefs), indent=2))
    except Exception:
        pass


def query_devices() -> List[Dict[str, Any]]:
    if sd is None:
        return []

    out: List[Dict[str, Any]] = []
    try:
        devs = sd.query_devices()
    except Exception:
        return out

    for i, d in enumerate(devs):
        out.append(
            {
                "index": int(i),
                "name": str(d.get("name", f"Device {i}")),
                "max_input_channels": int(d.get("max_input_channels", 0)),
                "max_output_channels": int(d.get("max_output_channels", 0)),
                "default_samplerate": float(d.get("default_samplerate", 0.0)),
            }
        )
    return out


def default_output_device_index() -> Optional[int]:
    if sd is None:
        return None
    try:
        di = sd.default.device  # (in, out)
        out = di[1] if isinstance(di, (list, tuple)) and len(di) >= 2 else None
        return int(out) if out is not None and int(out) >= 0 else None
    except Exception:
        return None


def default_input_device_index() -> Optional[int]:
    if sd is None:
        return None
    try:
        di = sd.default.device  # (in, out)
        inp = di[0] if isinstance(di, (list, tuple)) and len(di) >= 2 else None
        return int(inp) if inp is not None and int(inp) >= 0 else None
    except Exception:
        return None


def resolve_samplerate(output_device: Optional[int], requested: int) -> int:
    """Return a concrete sample rate for the engine (never 0)."""
    if sd is None:
        return int(requested) if int(requested) > 0 else 44100

    if int(requested) > 0:
        return int(requested)

    # AUTO: use output device default
    try:
        if output_device is None:
            output_device = default_output_device_index()
        if output_device is None:
            return 44100
        info = sd.query_devices(int(output_device))
        sr = int(float(info.get("default_samplerate", 44100)))
        return sr if sr > 0 else 44100
    except Exception:
        return 44100
