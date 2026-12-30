"""Find what bars have in common if they're the same up to their last notes, or except for their first note.

If what comes after each bar line is sorted, those with the most in common are next to each other. The same goes for
what comes before each one, read backwards.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from gen2smw.loops.song_steps import Phrase, SongSteps


class Variant(NamedTuple):
    """The part that two places have in common."""

    phrase: Phrase
    starts: tuple[int, int]
    ticks: int


class _Bars(NamedTuple):
    """Up to four bars from a bar line on, or back from it."""

    ids: Phrase  # the closest first
    line: int  # the first step after the bar line


def find_variants(song: SongSteps) -> Iterator[Variant]:
    """Everything that is longer than a bar but ends inside one, or longer than two but starts inside one."""
    after, before = _bars_after(song), _bars_before(song)
    for direction, bars in ((1, after), (-1, before)):
        for one, other in pairwise(sorted(bars)):
            size = _in_common(one, other, direction, song)
            starts = [bar.line if direction > 0 else bar.line - size for bar in (one, other)]
            phrase = song.ids[starts[0]:starts[0] + size]
            ticks = song.length(phrase, starts[0])
            fits = direction > 0 or ticks > 2 * song.bar and all(_follows_one_note(start, song) for start in starts)
            if ticks > song.bar and ticks % song.bar and abs(starts[0] - starts[1]) >= size and fits:
                yield Variant(phrase, (min(starts), max(starts)), ticks)


def _follows_one_note(place: int, song: SongSteps) -> bool:
    """Whether there's only one note in the same bar before a step."""
    notes = 0
    while place and song.snapped[place] % song.bar:
        place -= 1
        notes += song.steps[place].event is not None
    return notes == 1


def _bars_after(song: SongSteps) -> list[_Bars]:
    return [_Bars(song.ids[channel.start + place:channel.start + end], channel.start + place)
            for channel in song.channels for place in np.flatnonzero(channel.snapped % song.bar == 0).tolist()
            for end in [int(np.searchsorted(channel.ticks, channel.ticks[place] + song.four_bars))]]


def _bars_before(song: SongSteps) -> list[_Bars]:
    return [_Bars(song.ids[channel.start + start:channel.start + place][::-1], channel.start + place)
            for channel in song.channels for place in np.flatnonzero(channel.snapped % song.bar == 0).tolist()
            for start in [int(np.searchsorted(channel.ticks, channel.ticks[place] - song.four_bars))]]


def _in_common(one: _Bars, other: _Bars, direction: int, song: SongSteps) -> int:
    """How many steps are the same, up to the last one of those with a note."""
    size = next((size for size, (a, b) in enumerate(zip(one.ids, other.ids)) if a != b),
                min(len(one.ids), len(other.ids)))
    while size and not song.steps[one.line + size - 1 if direction > 0 else one.line - size].event:
        size -= 1
    return size
