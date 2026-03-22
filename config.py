from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# =========================
# Audio / Assets
# =========================
EXPECTED_SR = 44100  # Hz
OUTPUT_CHANNELS = 2

MAX_SAMPLER_PADS = 16           # 4x4
STEPS_PER_BAR = 16
BEATS_PER_BAR = 4

# Sequencer tracks (folder ./drum)
SEQ_TRACKS: List[str] = ["kick", "snare", "hihat", "openhat", "fx"]

# Project folders (relative to this file)
ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample"
DRUM_DIR = ROOT / "drum"
MASTER_GAIN = 0.85


def discover_sampler_samples() -> List[Path]:
    """
    Discovers contiguously-numbered WAV files: 01.wav, 02.wav, ...
    Stops at first missing index. Caps at MAX_SAMPLER_PADS.
    """
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for i in range(1, MAX_SAMPLER_PADS + 1):
        p = SAMPLE_DIR / f"{i:02d}.wav"
        if p.exists():
            paths.append(p)
        else:
            break
    return paths


def discover_drum_samples() -> Dict[str, Path]:
    """
    Requires exactly the five named WAVs in ./drum:
    kick.wav, snare.wav, hihat.wav, openhat.wav, fx.wav
    """
    DRUM_DIR.mkdir(parents=True, exist_ok=True)
    m: Dict[str, Path] = {}
    for name in SEQ_TRACKS:
        p = DRUM_DIR / f"{name}.wav"
        if p.exists():
            m[name] = p
    return m
