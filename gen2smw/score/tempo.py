"""Find how fast a song is: how long its sixteenth notes are.

Every tempo is tried, and the right one makes the times of the notes the most likely. Most notes start on a sixteenth.
Some are on a 32nd or a part of a triplet, a few are anywhere, and the game moves all of them by up to a frame.

All times here are in the game's frames, so it doesn't matter how long those are.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from gen2smw.score.notation import QUARTER, SIXTEENTH, SIXTY_FOURTH, THIRTY_SECOND

FASTEST, SLOWEST = 4.5, 9.6  # frames per sixteenth: 200 and 94 BPM, or 167 and 78 on a European console
# How many of the notes start on a multiple of so many ticks because it is one
SHARES = {QUARTER: 0.10, QUARTER // 2: 0.10, SIXTEENTH: 0.50, THIRTY_SECOND: 0.15, SIXTY_FOURTH: 0.03,
          2 * SIXTEENTH // 3: 0.06, SIXTEENTH // 3: 0.02}
MISSES = 1 / 3, 1.0  # the most that notes are off, in frames: half of them by the first at most
PARTS = 384  # how many places in a quarter are told apart
CLEARLY = 3.0  # how much more likely the right tempo is than any other: 20 times, as a logarithm
WELL = 1.0  # how likely each note is, on average, if they fit so well that it doesn't matter which tempo it is
USUAL_BAR = 16  # sixteenths
WINDOW = 16  # notes; enough to show whether they're in the tempo
LEAST = -0.6  # how likely each note in a window has to be, on average


class Count(NamedTuple):
    """How many sixteenths a loop has."""

    sixteenths: int
    is_clear: bool  # whether it's clearly better than all others, so that the song has a beat


def count_sixteenths(starts: np.ndarray, length: float) -> Count:
    """How many sixteenths a loop of so many frames has. If no tempo is clearly the best, it's whole bars.

    `starts` is when each note starts, in order.
    """
    counts = range(max(math.ceil(length / SLOWEST), 1), max(int(length / FASTEST), 1) + 1)
    likelihoods = {count: float(_likelihood_if_late(starts, length / count).max()) for count in counts}
    *_, second, best = sorted([0.0, 0.0, *likelihoods.values()])  # 0 is for notes that can be anywhere
    if best >= min(second + CLEARLY, WELL * len(starts)):
        return Count(max(counts, key=likelihoods.get), is_clear=True)
    return Count(max(counts, key=lambda count: (count % USUAL_BAR == 0, likelihoods[count])), is_clear=False)


def time_sixteenths(starts: np.ndarray) -> tuple[float, bool]:
    """How long a sixteenth is in a song that ends, and whether the notes fit that better than if they were anywhere.

    If several tempos fit a few notes, any of them will do.
    There's a whole number of ticks from the first note to the last.
    """
    length = float(np.ptp(starts))
    if length < FASTEST:
        return FASTEST, True  # a single chord fits any tempo
    ticks = range(math.ceil(length / SLOWEST * SIXTEENTH), int(length / FASTEST * SIXTEENTH) + 1)
    likelihoods = {sixteenth: float(_likelihood_if_late(starts, sixteenth).max())
                   for sixteenth in (length / count * SIXTEENTH for count in ticks)}
    best = max(likelihoods, key=likelihoods.get)
    return best, likelihoods[best] >= min(CLEARLY, WELL * len(starts))


def share_in_tempo(starts: np.ndarray, sixteenth: float) -> float:
    """How much of the song fits the tempo and isn't more than a frame later or sooner than usual."""
    return float(np.mean([fits for _, fits in _windows(starts, sixteenth)]))


def are_in_tempo(starts: np.ndarray, sixteenth: float) -> np.ndarray:
    """Which notes are in a part of the song like that."""
    fitting = np.zeros(len(starts), bool)
    for window, fits in _windows(starts, sixteenth):
        fitting[window] |= fits
    return fitting


def _windows(starts: np.ndarray, sixteenth: float) -> Iterator[tuple[slice, bool]]:
    """Every few notes, and whether they fit the tempo as well as the whole song does."""
    usual = _likelihood_if_late(starts, sixteenth).argmax()
    frame = math.ceil(PARTS / (4 * sixteenth))
    near = np.arange(usual - frame, usual + frame + 1) % PARTS
    last = max(len(starts) - WINDOW, 0)
    for first in [*range(0, last, WINDOW // 4), last]:
        window = slice(first, first + WINDOW)
        likelihood = _likelihood_if_late(starts[window], sixteenth)[near].max()
        yield window, likelihood >= LEAST * len(starts[window])


def _likelihood_if_late(starts: np.ndarray, sixteenth: float) -> np.ndarray:
    """How likely it is that notes start at these times if a sixteenth is so long, as a logarithm.

    There's one for each time that all of them can be late by: a part of a quarter for every entry.
    """
    tick = sixteenth / SIXTEENTH
    notes_at = np.bincount((starts / (tick * QUARTER) % 1 * PARTS).astype(int), minlength=PARTS)
    likely_at = np.log(likelihoods(tick, SHARES))
    return np.fft.irfft(np.fft.rfft(notes_at) * np.fft.rfft(likely_at).conj(), PARTS)


def likelihoods(tick: float, shares: dict[int, float]) -> np.ndarray:
    """How likely a note is at each place in a quarter, compared with a note that can be anywhere.

    `shares` is how many of the notes start on a multiple of so many ticks because it is one. The rest are anywhere.
    """
    places = np.arange(PARTS) / PARTS * QUARTER
    likely_at = np.full(PARTS, 1 - sum(shares.values()))
    for apart, share in shares.items():
        off = abs(places - apart * np.round(places / apart)) * tick
        for most in MISSES:
            likely_at += share / len(MISSES) * apart * tick * np.maximum(1 - off / most, 0) / most
    return likely_at
