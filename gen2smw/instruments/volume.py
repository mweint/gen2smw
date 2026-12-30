"""Measure how the volume of a recording changes over time."""

from __future__ import annotations

import numpy as np

from gen2smw.emulator import SNES_RATE

STEP = 0.01  # seconds between measurements


def levels(wave: np.ndarray) -> np.ndarray:
    """The volume in dB at every STEP."""
    size = round(STEP * SNES_RATE)
    power = np.convolve(wave ** 2, np.ones(2 * size) / (2 * size), "same")[size // 2::size]
    return 10 * np.log10(power + 1e-12)


def last_above(level: np.ndarray, below_peak: float) -> int:
    """The last STEP that is louder than this many dB below the peak."""
    return np.flatnonzero(level > level.max() - below_peak)[-1]
