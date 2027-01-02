"""Choose the grid most likely to produce the logged attacks with video-frame timing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import zip_longest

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
    """The likeliest tick within the video frame in which the game acted. The nearest one if none is a likely place."""
    nearest = min(high, max(low, round(time / tick)))

    def likely(at):
        off = abs(at * tick - time)
        fits = sum(max(1 - off / most, 0) / most for most in MISSES) / len(MISSES)
        return (fits * tick * sum(share * apart for apart, share in SHARES.items() if at % apart == 0)
                + (at == nearest) * (1 - sum(SHARES.values())))
    return max(range(max(low, math.ceil(time / tick - 1 / tick)), min(high, int(time / tick + 1 / tick)) + 1),
               key=likely, default=nearest)


def _origin(starts, sixteenth):
    """Where the grid starts that the attacks fit best. The first one may itself be early or late.

    It's at most a frame after the first attack, which then counts as on it.
    """
    late = _likelihood_if_late(starts - starts[0], sixteenth).argmax() * 4 * sixteenth / PARTS
    return starts[0] + (late - 1) % sixteenth + 1 - sixteenth


def _late(offsets, tick):
    """How many ticks a whole voice is late, like an echo of another one.

    Its notes then start together by that much after the grid, and not each at the likeliest place around it.
    Less than a frame late or early doesn't count, because the game acts once a frame.
    """
    likely = _likelihood_if_late(offsets, tick * SIXTEENTH)[:PARTS * SIXTEENTH // QUARTER]
    late = likely.argmax()
    ticks = round(late * QUARTER / PARTS)
    apart = min(ticks, SIXTEENTH - ticks) * tick
    return ticks if apart >= 1 and likely[late] > likely[0] + math.log(PARTS) else 0


def _grids(starts, sections, loop):
    """Where each section's grid starts, its tick in frames, and how many ticks until the next section or the loop's end.

    Steady sections are whole sixteenths long, so that a new tempo starts on the grid, and so does the loop's repeat.
    """
    ends = [starts[first] for first, _, _ in sections[1:]]
    spans = [end - starts[first] for (first, _, _), end in zip(sections, ends)]
    if loop is not None:
        back = max((i for i, (first, _, _) in enumerate(sections) if starts[first] <= loop[0]), default=0)
        spans.append(loop[1] - (loop[0] if back == len(ends) else starts[sections[-1][0]]))
    units = [_unit(starts[first:after] - starts[first], span)
             for (first, after, _), span in zip_longest(sections, spans)]
    origins = [_origin(starts[first:after], unit) if steady else starts[first]
               for (first, after, steady), unit in zip(sections, units)]
    ends = origins[1:]
    if loop is not None:  # as far past the grid as the loop's start is
        past = loop[0] - origins[back]
        ends.append(loop[1] - past + units[back] * round(past / units[back]))
    grids = []
    for i, (origin, unit, end) in enumerate(zip_longest(origins, units, ends)):
        ticks = math.inf
        if end is not None:
            whole = SIXTEENTH if all(steady for _, _, steady in sections[i:i + 2]) else 1
            ticks = whole * max(1, round((end - origin) / unit * SIXTEENTH / whole))
            unit = (end - origin) / ticks * SIXTEENTH
        grids.append((origin, unit / SIXTEENTH, ticks))
    return grids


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
    parts = [p for p in song.parts if not p.since]
    starts = np.array([p.start for p in parts]) / song.frame
    frame = song.frame / RATE
    sections = _sections(starts)
    placed, last, tempos = {}, {}, []
    loop, position = None, 0
    grids = _grids(starts, sections, song.loop and np.array([song.loop.start, song.loop.stop]) / song.frame)
    for (first, after, steady), (origin, tick, ticks) in zip(sections, grids):
        tempos.append((position, tick * frame))
        stop = position + ticks
        if song.loop and (first == 0 or starts[first] <= song.loop.start / song.frame):
            marker = position + max(0, round((song.loop.start / song.frame - origin) / tick))
        if song.loop and after == len(starts):
            stop += marker - SIXTEENTH * round(marker / SIXTEENTH)
            loop = range(marker, stop)
        voices = np.array([part.source.voice for part in parts[first:after]])
        late = {voice: _late(starts[first:after][voices == voice] - origin, tick) if steady else 0
                for voice in set(voices.tolist())}
        for part, time in zip(parts[first:after], starts[first:after]):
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
            offset = time - origin
            if steady:
                at = _attack(offset - late[voice] * tick, tick, low - late[voice], high - late[voice]) + late[voice]
            else:
                at = min(high, max(low, round(offset / tick)))
            placed[part] = last[voice] = min(position + at, stop - 1)
        position = stop
    beats = 6 if loop and len(loop) % (4 * QUARTER) and not len(loop) % (6 * QUARTER) else 4
    beat = Beat(tempos[0][1], {}, beats * QUARTER, loop, frame, tuple(tempos[1:]))
    for part in song.parts:  # the chip strikes a note again at its own speed, whatever the beat
        struck = last[part.source.voice] = placed.get(part, last[part.source.voice])
        beat.starts[part] = struck + beat.ticks(struck, part.since / RATE)
    return beat
