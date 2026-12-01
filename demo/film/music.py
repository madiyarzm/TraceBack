#!/usr/bin/env python3
"""
A short, calm ambient bed for the product film, synthesized here so it is
original and free to use: soft detuned pads over a slow Cmaj9 → Am9 → Fmaj9 →
G6/9 progression, a gentle sub, sparse bell notes, and a convolution reverb.
Deterministic (seeded), so every render sounds the same.

    python3 demo/film/music.py out.wav 36.5
"""
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 44100
rng = np.random.default_rng(7)

CHORDS = [  # MIDI notes: pad voicing, bass root
    ([60, 64, 67, 71, 74], 36),   # Cmaj9
    ([57, 60, 64, 67, 71], 33),   # Am9
    ([53, 57, 60, 64, 67], 29),   # Fmaj9
    ([55, 59, 62, 64, 69], 31),   # G6/9
]
BAR = 4.8  # seconds per chord: slow, unhurried


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def envelope(n: int, attack: float, release: float) -> np.ndarray:
    a, r = int(attack * SR), int(release * SR)
    env = np.ones(n)
    env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    env[-r:] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return env


def pad(notes: list[int], seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for i, m in enumerate(notes):
        f = hz(m)
        for ch, detune in enumerate((-0.0011, 0.0012)):
            ff = f * (1 + detune)
            phase = rng.uniform(0, 2 * np.pi)
            tone = (np.sin(2 * np.pi * ff * t + phase)
                    + 0.28 * np.sin(4 * np.pi * ff * t + phase * 1.3)
                    + 0.08 * np.sin(6 * np.pi * ff * t + phase * 0.7))
            shimmer = 1 + 0.12 * np.sin(2 * np.pi * (0.13 + 0.04 * i) * t + ch)
            out[:, ch] += tone * shimmer * (0.9 - 0.08 * i)
    return out * envelope(n, 1.6, 2.4)[:, None] / len(notes)


def bass(root: int, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * hz(root + 12) * t) * envelope(n, 0.9, 1.8)
    return np.stack([s, s], axis=1) * 0.55


def bell(m: int, seconds: float = 2.6) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.18 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6)) * np.exp(-t * 2.4)
    s *= np.minimum(1, t / 0.006)
    pan = rng.uniform(0.25, 0.75)
    return np.stack([s * (1 - pan), s * pan], axis=1) * 0.22


def reverb(x: np.ndarray, seconds: float = 3.2, wet: float = 0.38) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.stack([rng.standard_normal(n), rng.standard_normal(n)], axis=1) * np.exp(-t * 2.2)[:, None]
    ir = sosfilt(butter(2, 4200, 'low', fs=SR, output='sos'), ir, axis=0)
    ir /= np.abs(ir).sum(axis=0).max() / 6
    out = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], axis=1)
    return (1 - wet) * x + wet * out


def render(seconds: float) -> np.ndarray:
    total = int(seconds * SR)
    mix = np.zeros((total + SR * 6, 2))
    start, k = 0.0, 0
    while start < seconds:
        notes, root = CHORDS[k % len(CHORDS)]
        p = pad(notes, BAR + 2.4)
        b = bass(root, BAR + 1.8)
        i = int(start * SR)
        mix[i:i + len(p)] += p
        mix[i:i + len(b)] += b
        # A few bell notes from the chord, loosely on a slow pulse.
        for beat in range(6):
            if rng.random() < 0.55:
                m = int(rng.choice(notes)) + 12
                j = i + int((beat * BAR / 6 + rng.uniform(0, 0.12)) * SR)
                bl = bell(m)
                mix[j:j + len(bl)] += bl
        start += BAR
        k += 1
    mix = mix[:total]
    # Warmth: a whisper of filtered noise, then reverb and a gentle top cut.
    air = sosfilt(butter(2, [300, 2500], 'band', fs=SR, output='sos'), rng.standard_normal((total, 2)), axis=0) * 0.004
    mix = reverb(mix + air)
    mix = sosfilt(butter(2, 6000, 'low', fs=SR, output='sos'), mix, axis=0)
    fade_in, fade_out = int(1.4 * SR), int(2.6 * SR)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None] ** 2
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None] ** 2
    return mix / np.abs(mix).max() * 0.6


if __name__ == "__main__":
    path, seconds = sys.argv[1], float(sys.argv[2])
    wavfile.write(path, SR, (render(seconds) * 32767).astype(np.int16))
    print(f"✓ {path} ({seconds:.1f} s)")
