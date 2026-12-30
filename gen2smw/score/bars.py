"""Find how long the song's bars and beats are."""

from __future__ import annotations

from typing import NamedTuple

from gen2smw.score.notation import QUARTER, SIXTEENTH
from gen2smw.score.placed_note import PlacedNote

LENGTHS = range(12, 25, 2)  # sixteenths per bar, from 3/4 to 12/8
DOTTED_QUARTER = QUARTER * 3 // 2
MUCH_MORE = 1.5
NO_BASS = 0.25  # the first note isn't on a bar line if there's less bass than this there, compared with elsewhere


class Meter(NamedTuple):
    """How the song is counted, in ticks."""

    bar: int
    beat: int


WITHOUT_A_BEAT = Meter(4 * QUARTER, QUARTER)  # what a song repeats doesn't show its bars then


def find_meter(sixteenths: int, notes: list[PlacedNote]) -> Meter:
    """The bar is what the song repeats most. A bar of six quarters is two bars of 3/4.

    The song is usually a whole number of bars. If others repeat much more, or none fit, its last bar is short.
    """
    fits = {length: sixteenths % length == 0 for length in LENGTHS}
    repeats = {length: _repeats(notes, length) * (MUCH_MORE if fits[length] else 1) for length in LENGTHS}
    bar = SIXTEENTH * max(LENGTHS, key=lambda length: (repeats[length], fits[length]))
    beat = _beat_length(bar, notes)
    return Meter(bar // 2 if bar == 6 * beat else bar, beat)


def find_pickup(notes: list[PlacedNote], bar: int) -> int:
    """How many ticks come before the first bar line.

    A song starts on one, unless its bass almost never does that far into a bar, but often somewhere else.
    """
    first = SIXTEENTH * round(min(note.start for note in notes) / SIXTEENTH)
    bass = [0.0] * (bar // SIXTEENTH)
    for note in notes:
        if note.pitch:  # drums have none
            place = round((note.start - first) % bar / SIXTEENTH) % len(bass)
            bass[place] += min(note.wanted, bar) / 2 ** (note.pitch / 12)
    most = max(bass)
    return (first + (SIXTEENTH * bass.index(most) if bass[0] < NO_BASS * most else 0)) % bar


def _repeats(notes: list[PlacedNote], sixteenths: int) -> int:
    """How many notes are played again so many sixteenths later."""
    known = {(note.channel, note.start // SIXTEENTH, note.instrument) for note in notes}
    return sum((note.channel, note.start // SIXTEENTH + sixteenths, note.instrument) in known for note in notes)


def _beat_length(bar: int, notes: list[PlacedNote]) -> int:
    """A quarter or a dotted one, whichever has more notes on it, or a fourth of a bar that neither divides."""
    fitting = [beat for beat in (QUARTER, DOTTED_QUARTER) if bar % beat == 0] or [bar // 4]
    return max(fitting, key=lambda beat: _notes_on_beats(notes, bar, beat))


def _notes_on_beats(notes: list[PlacedNote], bar: int, beat: int) -> float:
    """How many notes start on each beat but the first of the bar, on average."""
    return sum(note.start % bar > 0 and note.start % beat == 0 for note in notes) / (bar // beat - 1)
