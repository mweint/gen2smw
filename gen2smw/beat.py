"""Choose the grid most likely to produce the logged attacks with video-frame timing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .reading.song import Part, Song
from .reading.vgm import RATE

DRIVER_TICK = 256 / 500  # seconds at tempo zero, from the driver's timer
SIXTEENTH, QUARTER, THIRTY_SECOND, SIXTY_FOURTH = 12, 48, 6, 3  # AddmusicK ticks
FASTEST, SLOWEST = 4.5, 9.6  # frames per sixteenth: 200 and 94 BPM, or 167 and 78 on a European console
# How many of the notes start on a multiple of so many ticks because it is one
SHARES = {QUARTER: 0.10, QUARTER // 2: 0.10, SIXTEENTH: 0.50, THIRTY_SECOND: 0.15, SIXTY_FOURTH: 0.03,
          2 * SIXTEENTH // 3: 0.06, SIXTEENTH // 3: 0.02}
MISSES = 1 / 3, 1.0  # the most that notes are off, in frames: half of them by the first at most
PARTS = 384  # how many places in a quarter are told apart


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


@dataclass(frozen=True)
class Beat:
    tick: float  # seconds
    starts: dict[Part, int]
    bar: int
    loop: range | None

    @property
    def tempo(self):
        return round(DRIVER_TICK / self.tick) - 1

    def ticks(self, start, seconds):
        return round(seconds / self.tick)


def _unit(starts, period):
    """A loop has whole sixteenths. An ending has whole ticks between its outer attacks."""
    span, unit = (period, 1) if period else (starts[-1], SIXTEENTH)
    if span < FASTEST:
        return FASTEST
    counts = range(math.ceil(span * unit / SLOWEST), int(span * unit / FASTEST) + 1)
    return max((span * unit / n for n in counts), key=lambda step: _likelihood_if_late(starts, step).max())


def _attack(time, tick, low, high):
    """Use the simplest subdivision within the video frame in which the game acted."""
    for division in (SIXTEENTH, THIRTY_SECOND, SIXTEENTH // 3, SIXTY_FOURTH):
        at = round(time / tick / division) * division
        if low <= at <= high and abs(at * tick - time) <= 1:
            return at
    return min(high, max(low, round(time / tick)))


def place(song: Song) -> Beat:
    starts = np.array([p.start for p in song.parts]) / song.frame
    unit = _unit(starts, len(song.loop) / song.frame if song.loop else None)
    tick = unit / SIXTEENTH
    loop = None
    if song.loop:
        first = round(song.loop.start / song.frame / tick)
        loop = range(first, first + round(len(song.loop) / song.frame / tick))
    placed, last = {}, {}
    for part, time in zip(song.parts, starts):
        voice = part.source.voice
        low = last.get(voice, -1) + 1
        high = math.inf if loop is None else loop.stop - 1
        placed[part] = last[voice] = _attack(time, tick, low, high)
    # Prefer common time, or six beats when it alone divides the period.
    beats = 6 if loop and len(loop) % (4 * QUARTER) and not len(loop) % (6 * QUARTER) else 4
    return Beat(tick * song.frame / RATE, placed, beats * QUARTER, loop)
