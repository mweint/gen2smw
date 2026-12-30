"""Notes that are on the beat, but have no length yet."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from gen2smw.reading.song import Sound
from gen2smw.score.notation import SideChange, Slide, Swell, TempoChange, VibratoChange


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


class Loudness(NamedTuple):
    """How a note's volume changes, as AddmusicK's v on each tick."""

    path: np.ndarray
    low: np.ndarray  # on each tick, it may be anywhere from here
    high: np.ndarray  # to here
    ties: frozenset[int] = frozenset([0])  # the ticks where the note has other commands anyway

    def both(self, other: Loudness) -> Loudness | None:
        """What suits this one and another, if anything does."""
        long, short = (self, other) if len(self.path) >= len(other.path) else (other, self)
        shared = slice(len(short.path))
        low, high = long.low.copy(), long.high.copy()
        low[shared] = np.maximum(low[shared], short.low)
        high[shared] = np.minimum(high[shared], short.high)
        return Loudness(long.path, low, high, self.ties & other.ties) if (low <= high).all() else None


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
    frame: float  # how long one of the game's is, in seconds
    rings: float = 0.0  # until it has faded away or is cut off, if its instrument has a release
    slides: tuple[Slide, ...] = ()
    vibrato: VibratoChange | None = None  # as in Event
    vibrato_changes: tuple[VibratoChange, ...] = ()
    loudness: Loudness | None = None  # if that changes in a way that its instrument doesn't do by itself
    volume: int | None = None  # as in Event, but as in its instrument
    swells: tuple[Swell, ...] = ()
    sides: tuple[SideChange, ...] = ()
    tempos: tuple[TempoChange, ...] = ()
    seam: float = math.inf  # until the song gets to where it loops, or to its loop: a longer note is tied there

    @property
    def last_change(self) -> int:
        """The tick into it where its vibrato, its volume or its speakers change the last time, or 0."""
        return max((change.at for change in (*self.vibrato_changes, *self.swells, *self.sides)), default=0)
