"""Find how fast a song is: how long its sixteenth notes are.

Every tempo is tried, and the right one makes the times of the notes the most likely. Most notes start on a sixteenth.
Some are on a 32nd or a part of a triplet, a few are anywhere, and the game moves all of them by up to a frame.
"""

from __future__ import annotations

import math

import numpy as np

from gen2smw.reading import vgm
from gen2smw.score.notation import QUARTER, SIXTEENTH, SIXTY_FOURTH, THIRTY_SECOND

FASTEST, SLOWEST = 0.075, 0.160  # seconds per sixteenth: 200 and 94 BPM
# How many of the notes start on a multiple of so many ticks because it is one
SHARES = {QUARTER: 0.10, QUARTER // 2: 0.10, SIXTEENTH: 0.50, THIRTY_SECOND: 0.15, SIXTY_FOURTH: 0.03,
          2 * SIXTEENTH // 3: 0.06, SIXTEENTH // 3: 0.02}
FRAME_SECONDS = vgm.FRAME / vgm.RATE
MISSES = FRAME_SECONDS / 3, FRAME_SECONDS  # the most that notes are off, in seconds: half of them by the first at most
PARTS = 384  # how many places in a quarter are told apart
CLEARLY = 3.0  # how much more likely the right tempo is than any other: 20 times, as a logarithm
WELL = 1.0  # how likely each note is, on average, if they fit so well that it doesn't matter which tempo it is
WINDOW = 16  # notes; enough to show whether they're in the tempo
LEAST = -0.6  # how likely each note in a window has to be, on average


def count_sixteenths(starts: np.ndarray, seconds: float) -> int | None:
    """How many sixteenths so many seconds have, or None if no tempo fits clearly better than all others.

    `starts` is when each note starts, in seconds, and in order.
    """
    counts = range(math.ceil(seconds / SLOWEST), int(seconds / FASTEST) + 1)
    likelihoods = [_likelihood_if_late(starts, seconds / count).max() for count in counts]
    *_, second, best = sorted([0.0, 0.0, *likelihoods])  # 0 is for notes that can be anywhere
    is_clear = best >= min(second + CLEARLY, WELL * len(starts))
    return counts[likelihoods.index(best)] if is_clear else None


def time_sixteenths(starts: np.ndarray) -> float:
    """How long a sixteenth is, in seconds, in a song that ends. If several tempos fit a few notes, any of them will do.

    There's a whole number of ticks from the first note to the last.
    """
    seconds = float(np.ptp(starts))
    if seconds < FASTEST:
        return FASTEST  # a single chord has no tempo
    ticks = range(math.ceil(seconds / SLOWEST * SIXTEENTH), int(seconds / FASTEST * SIXTEENTH) + 1)
    return max((seconds / count * SIXTEENTH for count in ticks),
               key=lambda length: _likelihood_if_late(starts, length).max())


def share_in_tempo(starts: np.ndarray, sixteenth: float) -> float:
    """How much of the song fits the tempo and isn't more than a frame later or sooner than usual."""
    usual = _likelihood_if_late(starts, sixteenth).argmax()
    frame = math.ceil(FRAME_SECONDS / (4 * sixteenth) * PARTS)
    near = np.arange(usual - frame, usual + frame + 1) % PARTS
    last = max(len(starts) - WINDOW, 0)
    windows = [starts[first:first + WINDOW] for first in [*range(0, last, WINDOW // 4), last]]
    return np.mean([_likelihood_if_late(window, sixteenth)[near].max() >= LEAST * len(window) for window in windows])


def _likelihood_if_late(starts: np.ndarray, sixteenth: float) -> np.ndarray:
    """How likely it is that notes start at these times if a sixteenth is so many seconds, as a logarithm.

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
