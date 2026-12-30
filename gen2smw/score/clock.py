"""When each tick of a song comes: how fast it is, or where it changes its tempo."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate, pairwise
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.instrument import Played
from gen2smw.reading import vgm
from gen2smw.reading.song import Song, is_struck
from gen2smw.score.notation import QUARTER, SIXTEENTH
from gen2smw.score.tempo import FRAME_SECONDS, count_sixteenths, share_in_tempo, time_sixteenths
from gen2smw.score.tempo_changes import Tempo, find_tempos

EIGHTH = QUARTER // 2
LIKELY = 0.5  # how well every tempo has to fit its notes if there are several
MOSTLY = 0.85  # how much of a song has to keep to its tempo, if the rest isn't in any
FEW = 64  # notes; almost any tempo fits fewer than these well enough


class Stretch(NamedTuple):
    """A part of the song that has one tempo."""

    start: int  # tick
    seconds: float  # when it starts
    tick: float  # how long one is, in seconds


@dataclass(frozen=True)
class Clock:
    """The song's tempos, first to last. If it changes them and loops, there's the first one again where it does."""

    stretches: tuple[Stretch, ...]
    looped: int = 0  # how many ticks are looped, or 0 if the song ends

    @property
    def changes(self) -> list[int]:
        """The ticks where another tempo starts."""
        return [stretch.start for stretch in self.stretches[1:]]

    @property
    def shortest_tick(self) -> float:
        return min(stretch.tick for stretch in self.stretches)

    def stretch_at(self, tick: int) -> Stretch:
        return next(stretch for stretch in reversed(self.stretches) if stretch.start <= tick)

    def divide(self, played: Played) -> Iterator[tuple[Stretch, Played]]:
        """The sounds of every stretch that has any. The first ones of a stretch can start a bit sooner than others."""
        begins = [-math.inf, *(stretch.seconds - FRAME_SECONDS / 2 for stretch in self.stretches[1:]), math.inf]
        for stretch, (begin, end) in zip(self.stretches, pairwise(begins)):
            sounds = {channel: [(sound, number) for sound, number in same_channel
                                if begin <= sound.start / vgm.RATE < end] for channel, same_channel in played.items()}
            if any(sounds.values()):
                yield stretch, sounds

    def ticks(self, start: int, seconds: float) -> float:
        """How many ticks there are in some time from a tick on."""
        ticks = 0
        for stretch, end in zip(self.stretches, [*self.changes, math.inf]):
            left = max(end - start - ticks, 0)
            if seconds / stretch.tick <= left:
                break
            ticks += left
            seconds -= left * stretch.tick
        return ticks + seconds / stretch.tick


def find_clock(song: Song, played: Played) -> Clock:
    """Find the song's tempo, or the ones that it changes between."""
    starts = np.sort([sound.start for sounds in played.values() for sound, _ in sounds if is_struck(sound)]) / vgm.RATE
    seconds = None if song.loop is None else song.seconds - song.loop
    steady = _steady_clock(starts, seconds)
    share = share_in_tempo(starts, steady.shortest_tick * SIXTEENTH) if steady else 0.0
    if not song.loop and (share < 1 or len(starts) < FEW):
        tempos = find_tempos(starts, None if seconds is None else starts[0] + seconds)
        if len(tempos) > 1 and all(tempo.fit >= LIKELY for tempo in tempos):
            return _changing_clock(tempos, loops=seconds is not None)
    if share < MOSTLY:
        raise ValueError("the beat can't be found: the notes don't fit one tempo clearly better than all others"
                         + (", and it can't change in a song with an intro" if song.loop else ""))
    return steady


def _steady_clock(starts: np.ndarray, seconds: float | None) -> Clock | None:
    """The clock of a song that has one tempo, if any fits. `seconds` is how long the loop is, if there's one."""
    if seconds is None:
        return Clock((Stretch(0, 0.0, time_sixteenths(starts) / SIXTEENTH),))
    looped = (count_sixteenths(starts, seconds) or 0) * SIXTEENTH
    return Clock((Stretch(0, 0.0, seconds / looped),), looped) if looped else None


def _changing_clock(tempos: list[Tempo], loops: bool) -> Clock:
    ends = [*accumulate(tempo.eighths * EIGHTH for tempo in tempos)]
    stretches = [Stretch(start, tempo.start, tempo.sixteenth / SIXTEENTH)
                 for start, tempo in zip([0, *ends], tempos)]
    if not loops:
        return Clock(tuple(stretches))
    seconds = stretches[-1].seconds + (ends[-1] - stretches[-1].start) * stretches[-1].tick
    return Clock((*stretches, Stretch(ends[-1], seconds, stretches[0].tick)), ends[-1])
