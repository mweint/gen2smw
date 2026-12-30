"""Follow the chip's own tremolo with AddmusicK's."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from gen2smw.instruments.volume import STEP

DEPTHS = np.arange(16, 256, 16)  # to try
WAITS = np.arange(0, 1, 0.05)  # the same, in turns
FLOOR = 24  # dB below the peak; it doesn't matter what is quieter


class Tremolo(NamedTuple):
    hz: float
    depth: int  # AddmusicK's, out of 256
    wait: float  # seconds until it starts


def strength(tremolo: Tremolo, seconds: np.ndarray) -> np.ndarray:
    """What a tremolo multiplies a sound with at some times. It starts at full volume."""
    turns = np.maximum(seconds - tremolo.wait, 0) * tremolo.hz % 1
    return (1 - (1 - abs(2 * turns - 1)) * tremolo.depth / 256) ** 2


def fit(level: np.ndarray, hz: float) -> Tremolo:
    """The tremolo at this speed that follows a volume best, while that also swells or fades slowly."""
    return min((Tremolo(hz, int(depth), wait / hz) for depth in DEPTHS for wait in WAITS),
               key=lambda tremolo: _error(level, tremolo))


def _error(level: np.ndarray, tremolo: Tremolo) -> float:
    """How far off a tremolo is with the slow changes that fit best."""
    seconds = np.arange(len(level)) * STEP
    without = level - 20 * np.log10(strength(tremolo, seconds))
    heard = level > level.max() - FLOOR
    slow = np.polynomial.Polynomial.fit(seconds[heard], without[heard], 3)
    return float(((without - slow(seconds))[heard] ** 2).mean())
