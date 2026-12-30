"""Let notes that are far apart in pitch share an instrument, if it suits all of them."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from typing import NamedTuple

from gen2smw.instruments.group import CLEARLY_BETTER, CLEARLY_OFF, CLOSE, Group, Grouper
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.listen import furthest_off
from gen2smw.instruments.record import borrowed
from gen2smw.instruments.sample import Loop
from gen2smw.instruments.tuning import WIDEST
from gen2smw.reading.fm_notes import Note

NEARLY = 0.35  # how much too far off an instrument can be for one that is made for all of the notes to suit them
SWITCHING = 2.0  # dB that the tone may be further off if the song always goes from one instrument to the other


class _Shared(NamedTuple):
    """Notes with one instrument, and the groups that had one for themselves before, with how far off their tone was."""

    group: Group
    before: list[tuple[Group, float]]


def share(groups: list[Group], grouper: Grouper) -> list[Group]:
    """The same notes with fewer instruments."""
    out: list[_Shared] = []
    for group in groups:
        shared = _Shared(group, [(group, grouper.average_tone_off(group))])
        while found := next(((other, both) for other in out if (both := _together(other, shared, grouper))), None):
            other, shared = found
            out.remove(other)
        out.append(shared)
    return [shared.group for shared in out]


def _together(one: _Shared, other: _Shared, grouper: Grouper) -> _Shared | None:
    """One instrument for the notes of both, if it's as good for them, or nearly if the song goes back and forth."""
    groups = sorted((one.group, other.group), key=lambda group: -len(group.notes))
    notes = [note for group in groups for note in group.notes]
    pitches = [hz for note in notes for _, hz in note.pitches]
    if not all(group.instrument for group in groups) or 12 * math.log2(max(pitches) / min(pitches)) > WIDEST:
        return None
    before = one.before + other.before
    furthest = max(CLOSE, *(group.off for group in groups))
    least = math.inf
    for owner in groups:
        make = partial(_borrowed_from, owner.make, notes, grouper.tuning)
        instrument = borrowed(owner.instrument, notes, grouper.tuning)
        off = furthest_off(instrument, notes, grouper.tuning, grouper.gain) if instrument else math.inf
        if off <= furthest and _keeps_tone(instrument, before, CLEARLY_BETTER, grouper):
            return _Shared(Group(notes, instrument, off, make), before)
        least = min(least, off)
    if least > furthest + NEARLY:
        return None
    both = grouper.group(notes)
    worse = CLEARLY_BETTER + SWITCHING * _switches(*(group.notes for group in groups))
    return _Shared(both, before) if both.off <= furthest and _keeps_tone(both.instrument, before, worse, grouper) else None


def _keeps_tone(instrument: Instrument, before: list[tuple[Group, float]], worse: float, grouper: Grouper) -> bool:
    """Whether the tone of each group's notes is still good, or at most so many dB further off with this instrument."""
    return all(grouper.average_tone_off(group._replace(instrument=instrument)) < max(CLEARLY_OFF, tone + worse)
               for group, tone in before)


def _borrowed_from(make: Callable[..., Instrument | None], notes: list[Note], tuning: float, top: float,
                   **settings: Loop) -> Instrument | None:
    instrument = make(top, **settings)
    return instrument and borrowed(instrument, notes, tuning)


def _switches(notes: list[Note], others: list[Note]) -> float:
    """How often a voice goes from one of two lots of notes to the other, from 0 to 1 if it always does."""
    in_order = sorted([(note.voice, note.start, 0) for note in notes] + [(note.voice, note.start, 1) for note in others])
    switches = sum(note[0] == after[0] and note[2] != after[2] for note, after in pairwise(in_order))
    return min(switches / (2 * min(len(notes), len(others))), 1.0)
