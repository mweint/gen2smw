"""Measure how the volume of a recording changes over time."""

from __future__ import annotations

import math

import numpy as np
import scipy.signal as ss
from scipy import fft

from gen2smw.emulator import SNES_RATE

STEP = 0.01  # seconds between measurements
GONE = 25  # dB below the peak: too quiet to hear under the rest of the song
SIZE = round(STEP * SNES_RATE)  # samples in a STEP
WINDOW = ss.windows.hann(2 * SIZE, sym=False)
BANDS = np.geomspace(3, SIZE, 8).astype(int)  # where each one starts in a spectrum of two STEPs


def levels(wave: np.ndarray) -> np.ndarray:
    """The volume in dB at every STEP."""
    steps = max(1, math.ceil((len(wave) - SIZE // 2) / SIZE))
    padded = np.zeros((steps + 1) * SIZE)  # so that each power is of the STEPs before and after its middle
    padded[SIZE // 2:SIZE // 2 + len(wave)] = wave[:len(padded) - SIZE // 2] ** 2
    power = padded.reshape(-1, SIZE).sum(1)
    return 10 * np.log10((power[:-1] + power[1:]) / (2 * SIZE) + 1e-12)


def band_power(wave: np.ndarray, steps: int) -> np.ndarray:
    """The power in eight frequency bands (rows) for the first STEPs (columns).

    It's what scipy's stft gives. That one runs out of memory in a browser if a note is longer than 16 seconds.
    """
    steps = min(steps, math.ceil(max(len(wave) / SIZE, 2)) + 1)
    wave = wave[:steps * SIZE]
    halves = np.pad(wave, (SIZE, steps * SIZE - len(wave))).reshape(-1, SIZE)
    spectrum = fft.rfft(np.hstack([halves[:-1], halves[1:]]) * (WINDOW / WINDOW.sum()).astype(wave.dtype))
    return np.add.reduceat(abs(spectrum) ** 2, BANDS, axis=1).T + 1e-12


def last_above(level: np.ndarray, below_peak: float) -> int:
    """The last STEP that is louder than this many dB below the peak."""
    return np.flatnonzero(level > level.max() - below_peak)[-1]
