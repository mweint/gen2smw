"""Play samples at any speed the way the S-DSP does. It mixes each moment from the two samples before and after it."""

from __future__ import annotations

import numpy as np

MIXED = 4  # samples
MOMENTS = 256  # between one sample and the next


def _shares() -> np.ndarray:
    """How much of each of the four samples is in each moment, by a formula that gives the numbers of the S-DSP."""
    distances = np.arange(MIXED // 2 * MOMENTS) + 0.5
    size = 2 * len(distances)
    window = 0.42 + 0.5 * np.cos(2 * np.pi * distances / (size - 1)) + 0.08 * np.cos(4 * np.pi * distances / (size - 1))
    weights = np.sin(1.28 * np.pi * distances / size) * window / distances
    moments = np.arange(MOMENTS)
    shares = weights[np.stack([MOMENTS + moments, moments, MOMENTS - 1 - moments, 2 * MOMENTS - 1 - moments], axis=1)]
    return shares / shares.sum(axis=1, keepdims=True)


SHARES = _shares()
OF_EACH_SAMPLE = np.ascontiguousarray(SHARES.T)


def play(samples: np.ndarray, places: np.ndarray) -> np.ndarray:
    """What it plays at some places in the samples. There has to be one more before them, and two after them."""
    before = places.astype(int)
    moments = ((places - before) * MOMENTS).astype(int)
    return sum(samples[number:][before] * shares[moments] for number, shares in enumerate(OF_EACH_SAMPLE))


def dulled(frequencies: np.ndarray) -> np.ndarray:
    """How much is left of these frequencies, which are shares of the sample rate up to a half."""
    return np.interp(frequencies, FREQUENCIES, LEFT)


def _left_of(frequency: float) -> float:
    distances = np.arange(MOMENTS)[:, None] / MOMENTS - np.arange(-1, MIXED - 1)
    return (SHARES * np.cos(2 * np.pi * frequency * distances)).sum() / MOMENTS


FREQUENCIES = np.linspace(0, 0.5, 51)
LEFT = [*map(_left_of, FREQUENCIES)]
