"""Measure how the volume of a recording changes over time."""

from __future__ import annotations

import math

import numpy as np
import scipy.signal as ss
from scipy import fft

from gen2smw.emulator import SNES_RATE

STEP = 0.01  # seconds between measurements
GONE = 25  # dB below the peak: too quiet to hear under the rest of the song


def levels(wave: np.ndarray) -> np.ndarray:
    """The volume in dB at every STEP."""
    size = round(STEP * SNES_RATE)
    steps = max(1, math.ceil((len(wave) - size // 2) / size))
    padded = np.zeros((steps + 1) * size)  # so that each power is of the STEPs before and after its middle
    padded[size // 2:size // 2 + len(wave)] = wave[:len(padded) - size // 2] ** 2
    power = padded.reshape(-1, size).sum(1)
    return 10 * np.log10((power[:-1] + power[1:]) / (2 * size) + 1e-12)


def band_power(wave: np.ndarray, steps: int) -> np.ndarray:
    """The power in eight frequency bands (rows) for the first STEPs (columns).

    It's what scipy's stft gives. That one runs out of memory in a browser if a note is longer than 16 seconds.
    """
    size = round(STEP * SNES_RATE)
    steps = min(steps, math.ceil(max(len(wave) / size, 2)) + 1)
    wave = wave[:steps * size]
    halves = np.pad(wave, (size, steps * size - len(wave))).reshape(-1, size)
    window = ss.windows.hann(2 * size, sym=False)
    spectrum = fft.rfft(np.hstack([halves[:-1], halves[1:]]) * (window / window.sum()).astype(wave.dtype))
    edges = np.geomspace(3, spectrum.shape[1] - 1, 8).astype(int)
    return np.add.reduceat(abs(spectrum) ** 2, edges, axis=1).T + 1e-12


def last_above(level: np.ndarray, below_peak: float) -> int:
    """The last STEP that is louder than this many dB below the peak."""
    return np.flatnonzero(level > level.max() - below_peak)[-1]
