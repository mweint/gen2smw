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
WINDOW = ss.windows.hann(SNES_RATE // 20, sym=False)  # 50 ms resolves two periods at 40 Hz
# 20 Hz to 10 kHz in the bands that the ear tells apart (Glasberg & Moore 1990). An octave would hide a partial that's
# missing behind the one next to it.
BANDS = np.unique(np.rint((10 ** (np.arange(1, 36) / 21.4) - 1) / 0.00437 * len(WINDOW) / SNES_RATE).astype(int))


def levels(wave: np.ndarray) -> np.ndarray:
    """The volume in dB at every STEP."""
    steps = max(1, math.ceil((len(wave) - SIZE // 2) / SIZE))
    padded = np.zeros((steps + 1) * SIZE)  # so that each power is of the STEPs before and after its middle
    padded[SIZE // 2:SIZE // 2 + len(wave)] = wave[:len(padded) - SIZE // 2] ** 2
    power = padded.reshape(-1, SIZE).sum(1)
    return 10 * np.log10((power[:-1] + power[1:]) / (2 * SIZE) + 1e-12)


def band_power(wave: np.ndarray, steps: int) -> np.ndarray:
    """Power per band, measured every STEP around the proposed loop."""
    padded = np.pad(wave[:steps * SIZE], len(WINDOW) // 2)
    starts = np.arange(0, len(padded) - len(WINDOW) + 1, SIZE)[:steps]
    frames = padded[starts[:, None] + np.arange(len(WINDOW))]
    spectrum = fft.rfft(frames * (WINDOW / WINDOW.sum()).astype(wave.dtype))
    return np.add.reduceat(abs(spectrum) ** 2, BANDS, axis=1)[:, :-1].T + 1e-12


def last_above(level: np.ndarray, below_peak: float) -> int:
    """The last STEP that is louder than this many dB below the peak."""
    return np.flatnonzero(level > level.max() - below_peak)[-1]
