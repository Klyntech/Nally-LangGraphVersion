"""Lightweight sample synthesis for Afrobeats kit → WAV.

No external sample packs required. Sounds are procedural so the agent
can always render MP3/WAV offline.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import numpy as np

SR = 44100


def _env(n: int, attack: float, release: float) -> np.ndarray:
    a = max(1, int(SR * attack))
    r = max(1, int(SR * release))
    e = np.ones(n, dtype=np.float64)
    if a < n:
        e[:a] = np.linspace(0, 1, a)
    else:
        e[:] = np.linspace(0, 1, n)
        return e
    tail = n - a
    if r < tail:
        e[-r:] = np.linspace(1, 0, r)
        e[a : n - r] = 1.0
    else:
        e[a:] = np.linspace(1, 0, tail)
    return e


def kick(duration=0.35) -> np.ndarray:
    n = int(SR * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    # pitch sweep 120→40 Hz
    freq = 120 * (0.35 ** t)
    body = np.sin(2 * math.pi * freq * t)
    click = np.sin(2 * math.pi * 1800 * t) * np.exp(-t * 80)
    return (0.85 * body + 0.15 * click) * _env(n, 0.002, duration * 0.9)


def clap(duration=0.2) -> np.ndarray:
    n = int(SR * duration)
    noise = np.random.randn(n)
    # band-ish via simple difference
    noise = np.diff(noise, prepend=noise[0])
    e = np.exp(-np.linspace(0, 12, n))
    # multi-burst
    bursts = np.zeros(n)
    for off in (0, int(0.012 * SR), int(0.024 * SR)):
        if off < n:
            bursts[off:] += noise[: n - off] * e[: n - off]
    return 0.55 * bursts / (np.max(np.abs(bursts)) + 1e-9)


def rim(duration=0.12) -> np.ndarray:
    n = int(SR * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    sig = np.sin(2 * math.pi * 900 * t) * np.exp(-t * 40)
    sig += 0.4 * np.sin(2 * math.pi * 1400 * t) * np.exp(-t * 50)
    return 0.45 * sig


def shaker(duration=0.05) -> np.ndarray:
    n = int(SR * duration)
    noise = np.random.randn(n)
    e = np.exp(-np.linspace(0, 25, n))
    return 0.25 * noise * e


def hihat(duration=0.06, open_=False) -> np.ndarray:
    n = int(SR * (0.18 if open_ else duration))
    noise = np.random.randn(n)
    e = np.exp(-np.linspace(0, 8 if open_ else 30, n))
    return (0.22 if open_ else 0.18) * noise * e


def conga(duration=0.18, high=False) -> np.ndarray:
    n = int(SR * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    f0 = 220 if high else 160
    sig = np.sin(2 * math.pi * f0 * t) * np.exp(-t * 18)
    sig += 0.3 * np.sin(2 * math.pi * f0 * 2.1 * t) * np.exp(-t * 25)
    return 0.4 * sig


def cowbell(duration=0.12) -> np.ndarray:
    n = int(SR * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    sig = np.sin(2 * math.pi * 560 * t) + 0.6 * np.sin(2 * math.pi * 845 * t)
    return 0.3 * sig * np.exp(-t * 22)


def log_drum(freq: float, duration=0.28) -> np.ndarray:
    n = int(SR * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    # woody transient + sine body
    body = np.sin(2 * math.pi * freq * t)
    body += 0.25 * np.sin(2 * math.pi * freq * 2 * t)
    click = np.random.randn(n) * np.exp(-t * 60) * 0.15
    return 0.7 * body * np.exp(-t * 6) + click


def tom(duration=0.2) -> np.ndarray:
    n = int(SR * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    f = 120 * (0.6 ** t)
    return 0.4 * np.sin(2 * math.pi * f * t) * np.exp(-t * 10)


_CACHE: dict[str, np.ndarray] = {}


def sample_for(note: int, velocity: int = 100) -> np.ndarray:
    key = f"{note}:{velocity}"
    if key in _CACHE:
        return _CACHE[key]
    v = max(1, min(127, velocity)) / 127.0
    if note == 36:
        s = kick()
    elif note == 39:
        s = clap()
    elif note == 37:
        s = rim()
    elif note == 42:
        s = hihat(open_=False)
    elif note == 46:
        s = hihat(open_=True)
    elif note == 62:
        s = conga(high=True)
    elif note == 64:
        s = conga(high=False)
    elif note == 70:
        s = shaker()
    elif note == 56:
        s = cowbell()
    elif note == 45:
        s = tom()
    else:
        # pitched log / melodic
        freq = 440.0 * (2 ** ((note - 69) / 12))
        s = log_drum(freq)
    s = s * v
    _CACHE[key] = s
    return s


def render_events(
    events: list[tuple[float, int, int]],
    duration_s: float,
) -> np.ndarray:
    """events: (time_sec, midi_note, velocity)"""
    n = int(SR * duration_s) + SR  # pad
    buf = np.zeros(n, dtype=np.float64)
    for t, note, vel in events:
        start = int(t * SR)
        if start >= n:
            continue
        sig = sample_for(note, vel)
        end = min(n, start + len(sig))
        buf[start:end] += sig[: end - start]
    peak = np.max(np.abs(buf)) or 1.0
    buf = buf / peak * 0.92
    return buf


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1, 1)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def wav_to_mp3(wav_path: Path, mp3_path: Path) -> bool:
    import subprocess

    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-qscale:a",
            "2",
            str(mp3_path),
        ],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0 and mp3_path.is_file()
