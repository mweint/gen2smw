"""Choose the grid most likely to produce the logged attacks with video-frame timing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .reading.song import Part, Song
from .reading.vgm import FRAME, RATE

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
    frame: float = FRAME / RATE
    changes: tuple[tuple[int, float], ...] = ()  # tick of change and new seconds per tick

    @property
    def tempo(self):
        return round(DRIVER_TICK / self.tick) - 1

    def at(self, start):
        return next((unit for pos, unit in reversed(self.changes) if pos <= start), self.tick)

    def seconds(self, start, ticks):
        unit = self.at(start)
        seconds = ticks * unit
        for pos, after in self.changes:
            if pos > start:
                seconds += np.maximum(ticks - (pos - start), 0) * (after - unit)
                unit = after
        return seconds

    def duration(self, start, seconds):
        unit, now = self.at(start), start
        for pos, after in self.changes:
            if pos > now:
                span = (pos - now) * unit
                if seconds <= span:
                    break
                seconds -= span
                now, unit = pos, after
        return now - start + seconds / unit

    def ticks(self, start, seconds):
        return round(self.duration(start, seconds))


def _unit(starts, period):
    """A loop has whole sixteenths. An ending has whole ticks between its outer attacks."""
    span, unit = (period, 1) if period else (starts[-1], SIXTEENTH)
    if span < FASTEST:
        return FASTEST
    counts = range(math.ceil(span * unit / SLOWEST), int(span * unit / FASTEST) + 1)
    return max((span * unit / n for n in counts), default=span,
               key=lambda step: _likelihood_if_late(starts, step).max())


def _attack(time, tick, low, high):
    """Use the simplest subdivision within the video frame in which the game acted."""
    for division in (SIXTEENTH, THIRTY_SECOND, SIXTEENTH // 3, SIXTY_FOURTH):
        at = round(time / tick / division) * division
        if low <= at <= high and abs(at * tick - time) <= 1:
            return at
    return min(high, max(low, round(time / tick)))


def _sections(starts):
    """Choose the tempo path by likelihood. A change must pay for specifying another tempo and phase."""
    attacks = starts[np.r_[True, np.diff(starts) > 0.5]]  # chords within half a frame count once
    bar = 4 * QUARTER // SIXTEENTH
    windows = np.array_split(attacks, max(1, len(attacks) // bar))
    if len(windows) == 1:
        return [(0, len(starts), True)]
    # Resolution for one frame of drift over the longest window.
    size = math.ceil(np.log(SLOWEST / FASTEST) * max(np.ptp(w) for w in windows))
    units = np.geomspace(FASTEST, SLOWEST, max(2, size))
    shapes = np.array([np.log(likelihoods(u / SIXTEENTH, SHARES)) for u in units])
    cost = math.log(len(units) * PARTS)
    scores, previous = np.zeros(len(units)), []
    for w in windows:
        # Fold the attacks into one quarter. Correlation scores every possible phase.
        phase = ((w - w[0]) / (units[:, None] * 4) % 1 * PARTS).astype(int)
        bins = np.zeros_like(shapes)
        np.add.at(bins, (np.arange(len(units))[:, None], phase), 1)
        likelihood = np.fft.irfft(np.fft.rfft(bins) * np.fft.rfft(shapes).conj()).max(axis=1)
        best = scores.argmax()
        parent = np.where(scores >= scores[best] - cost, np.arange(len(units)), best)
        previous.append(parent)
        scores = np.maximum(scores, scores[best] - cost) + likelihood
    if scores.max() < len(attacks) * 0.5:  # log likelihood per attack for a discernible beat
        return [(0, len(starts), False)]
    choice, ends = scores.argmax(), [len(starts)]
    for w, parent in reversed(list(zip(windows, previous))):
        if choice != parent[choice]:
            ends.append(int(np.searchsorted(starts, w[0])))
        choice = parent[choice]
    return [(a, b, True) for a, b in zip([0, *ends[:0:-1]], reversed(ends))]


def place(song: Song) -> Beat:
    starts = np.array([p.start for p in song.parts]) / song.frame
    frame = song.frame / RATE
    sections = _sections(starts)
    placed, last, tempos = {}, {}, []
    loop, position = None, 0
    for first, after, steady in sections:
        start = starts[first]
        span = None
        if after < len(starts):
            span = starts[after] - start
        elif song.loop:
            span = (len(song.loop) if len(sections) == 1 else song.loop.stop) / song.frame
            if len(sections) > 1:
                span -= start
        unit = _unit(starts[first:after] - start, span)
        tick = unit / SIXTEENTH
        tempos.append((position, tick * frame))
        stop = position + round(span / tick) if span else math.inf
        if song.loop and start <= song.loop.start / song.frame:
            marker = position + round((song.loop.start / song.frame - start) / tick)
        if song.loop and after == len(starts):
            loop = range(marker, stop + (marker if len(sections) == 1 else 0))
            stop = loop.stop
        for part, time in zip(song.parts[first:after], starts[first:after]):
            voice = part.source.voice
            low = max(0, last.get(voice, -1) + 1 - position)
            high = stop - position - 1
            if song.loop:
                # Rounding must not put a loop attack in the introduction, or
                # an introduction attack in the repeated portion of a channel.
                if part.start < song.loop.start:
                    high = min(high, marker - position - 1)
                else:
                    low = max(low, marker - position)
            offset = time - start
            at = _attack(offset, tick, low, high) if steady else min(high, max(low, round(offset / tick)))
            placed[part] = last[voice] = min(position + at, stop - 1)
        position = stop
    beats = 6 if loop and len(loop) % (4 * QUARTER) and not len(loop) % (6 * QUARTER) else 4
    return Beat(tempos[0][1], placed, beats * QUARTER, loop, frame, tuple(tempos[1:]))
