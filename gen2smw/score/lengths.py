"""Pick how long each note is written, with as few different lengths and gates per instrument as possible."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

from gen2smw.score.beat import FRAME_SECONDS
from gen2smw.score.notation import LONGEST_NOTE, SETTLE, SIXTEENTH, SIXTY_FOURTH, THIRTY_SECOND
from gen2smw.score.placed_note import PlacedNote

# How much of a note sounds with q0 to q7, in 256ths, from AddmusicK's main.asm
GATES = 0x33, 0x66, 0x80, 0x99, 0xB3, 0xCC, 0xE6, 0xFF
SPLIT_FROM = 128  # ticks; AddmusicK splits a note from this length on, into parts of LONGEST_NOTE
FILL = 0  # stands for as long as there is room: up to the next note or the end of a bar


class Length(NamedTuple):
    """How a note is written."""

    ticks: int
    gate: int


class _Option(NamedTuple):
    """A gate and a length that a note can have."""

    gate: int
    length: int  # ticks, or FILL


_Options = dict[_Option, int]  # how many ticks each one is
_Bar = list[int]  # the indexes of its notes


@dataclass(frozen=True)
class _Group:
    """Notes that should get the same length, and the options that suit them all."""

    indexes: list[int]  # of the notes
    options: _Options


def choose_lengths(notes: list[PlacedNote], bar: int, tick: float) -> list[Length]:
    """A length and gate for every note."""
    groups = _group(notes, bar, tick)
    lengths: dict[int, Length] = {}
    for instrument in {note.instrument for note in notes}:
        left = [group for group in groups if notes[group.indexes[0]].instrument == instrument]
        while left:
            gate = _most_common_gate(left)
            lengths |= _lengths_with(gate, [group for group in left if gate in _gates(group)])
            left = [group for group in left if gate not in _gates(group)]
    return [lengths[index] for index in range(len(notes))]


def _lengths_with(gate: int, groups: list[_Group]) -> dict[int, Length]:
    """The length of each note in some groups that can all have this gate."""
    lengths = {}
    while groups:
        option = _most_common_option(gate, groups)
        for group in groups:
            if option in group.options:
                lengths |= dict.fromkeys(group.indexes, Length(group.options[option], gate))
        groups = [group for group in groups if option not in group.options]
    return lengths


def _gates(group: _Group) -> set[int]:
    return {option.gate for option in group.options}


def _most_common_gate(groups: list[_Group]) -> int:
    """The gate that suits the most notes, and the highest one if there's a tie."""
    votes: Counter[int] = Counter()
    for group in groups:
        for gate in _gates(group):
            votes[gate] += len(group.indexes)
    return max(votes, key=lambda gate: (votes[gate], gate))


def _most_common_option(gate: int, groups: list[_Group]) -> _Option:
    """The option that suits the most notes. If there's a tie, the one without a rest after it, or else the longest."""
    votes: Counter[_Option] = Counter()
    for group in groups:
        for option in group.options:
            if option.gate == gate:
                votes[option] += len(group.indexes)
    return max(votes, key=lambda option: (votes[option], option.length == FILL, option.length))


def _group(notes: list[PlacedNote], bar: int, tick: float) -> list[_Group]:
    """Group the notes that are in the same place in bars that are the same.

    A frame more or less would otherwise hide the repeats.
    """
    options = [_fitting_options(note, bar, tick) for note in notes]
    groups = []
    for bars in _same_bars(notes, bar):
        while bars:
            merged, bars = _merge(bars, options)
            groups += merged
    return groups


def _same_bars(notes: list[PlacedNote], bar: int) -> list[list[_Bar]]:
    """The bars that have the same notes, together."""
    bars: dict[tuple[int, int], _Bar] = {}
    for index, note in enumerate(notes):
        bars.setdefault((note.channel, note.start // bar), []).append(index)
    same: dict[tuple, list[_Bar]] = {}
    for indexes in bars.values():
        bar_notes = [notes[index] for index in indexes]
        content = tuple((note.start % bar, note.instrument, note.pitch, note.slides) for note in bar_notes)
        same.setdefault(content, []).append(indexes)
    return list(same.values())


def _merge(bars: list[_Bar], options: list[_Options]) -> tuple[list[_Group], list[_Bar]]:
    """Merge the first bar with all others that can have the same lengths. Returns its notes, and the other bars."""
    first, *others = bars
    groups = [_Group([index], options[index]) for index in first]
    left = []
    for indexes in others:
        shared = [dict(group.options.items() & options[index].items()) for group, index in zip(groups, indexes)]
        if all(shared):
            groups = [_Group([*group.indexes, index], both) for group, index, both in zip(groups, indexes, shared)]
        else:
            left.append(indexes)
    return groups, left


def _fitting_options(note: PlacedNote, bar: int, tick: float) -> _Options:
    """The plainest lengths that end within a frame of the game's, or else the closest ones."""
    frame, wanted = FRAME_SECONDS / tick, min(note.wanted, note.lasts)
    room = _room(note, wanted - frame, bar)
    for grid in (SIXTEENTH, THIRTY_SECOND, SIXTY_FOURTH, 1):
        options = _options_ending_on(grid, note, room)
        errors = {option: abs(_sounding(note, ticks, option.gate) - wanted) for option, ticks in options.items()}
        closest = min(errors.values())
        if closest <= frame:
            break
    return {option: options[option] for option, error in errors.items() if error <= max(frame, closest)}


def _room(note: PlacedNote, shortest: float, bar: int) -> int:
    """Ticks to the next note, or to the end of a bar if the note doesn't have to go past it."""
    bar_end = bar - note.start % bar
    more_bars = math.ceil(max(shortest - bar_end, 0) / bar)
    return min(note.room, bar_end + more_bars * bar)


def _options_ending_on(grid: int, note: PlacedNote, room: int) -> _Options:
    """Every gate with every length that ends on a multiple of `grid` ticks or fills the room."""
    shortest = note.slides[-1].at + SETTLE if note.slides else 0
    ends = range(grid - note.start % grid, room + 1, grid)
    lengths = {FILL: room} | {length: length for length in ends if length >= shortest}
    # A note that rests after a fifth of its length is a shorter note.
    return {_Option(gate, length): ticks for gate in range(len(GATES)) for length, ticks in lengths.items()
            if gate > 0 or note.slides or length == FILL}


def _sounding(note: PlacedNote, length: int, gate: int) -> float:
    """Ticks that a note sounds. The gate only counts after the last bend, except in a note written as one length."""
    tied = 0 if not note.slides or _is_one_length(note, length) else note.slides[-1].at
    return min(tied + _key_off(length - tied, gate), note.lasts)


def _is_one_length(note: PlacedNote, length: int) -> bool:
    """Whether a note that bends is still written as one length: it slides once, by whole semitones."""
    if len(note.slides) > 1 or length > LONGEST_NOTE:
        return False
    slide = note.slides[0]
    return slide.ticks > 0 and slide.pitch % 1 == note.pitch % 1


def _key_off(length: int, gate: int) -> int:
    """Ticks until AddmusicK lets go of a note. If it splits it, the gate only counts for the last part."""
    last = length if length < SPLIT_FROM else (length - 1) % LONGEST_NOTE + 1
    return length - last + max(last * GATES[gate] >> 8, 1)
