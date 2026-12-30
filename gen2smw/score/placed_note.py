"""Notes that are on the beat, but have no length yet."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gen2smw.reading.song import Sound
from gen2smw.score.notation import Slide, VibratoChange


@dataclass(frozen=True)
class Bend:
    """How a note's pitch moves: the semitone it's at on each tick."""

    path: np.ndarray
    low: np.ndarray  # on each tick, it may be anywhere from here
    high: np.ndarray  # to here

    def both(self, other: Bend) -> Bend | None:
        """What suits this one and another, if anything does."""
        long, short = (self, other) if len(self.path) >= len(other.path) else (other, self)
        shared = slice(len(short.path))
        low, high = long.low.copy(), long.high.copy()
        low[shared] = np.maximum(low[shared], short.low)
        high[shared] = np.minimum(high[shared], short.high)
        return Bend(long.path, low, high) if (low <= high).all() else None

    def first_miss(self, line: np.ndarray, start: int) -> int:
        """The first tick from `start` on where a line of pitches is too far off, or the end."""
        misses = (line < self.low)[start:] | (line > self.high)[start:]
        return start + int(np.append(misses, True).argmax())


@dataclass(frozen=True)
class PlacedSound:
    """A sound of the game, and the tick that it's on."""

    channel: int
    start: int
    instrument: int
    original: Sound


@dataclass(frozen=True)
class PlacedNote:
    """A note that still needs a length. Times are in ticks."""

    channel: int
    start: int
    instrument: int
    pitch: float
    bend: Bend | None
    room: float  # until the next note, if there is one
    wanted: float  # how long it should sound
    lasts: float  # until it has faded away
    tick: float  # how long one is when it starts, in seconds
    rings: float = 0.0  # until it has faded away or is cut off, if its instrument has a release
    slides: tuple[Slide, ...] = ()
    vibrato: VibratoChange | None = None  # as in Event
    vibrato_changes: tuple[VibratoChange, ...] = ()
    seam: float = math.inf  # until the song gets to where it loops, or to its loop: a longer note is tied there
