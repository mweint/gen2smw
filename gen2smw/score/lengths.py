"""Pick how long each note is written, with as few different lengths and gates per instrument as possible."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

from gen2smw.score.notation import LONGEST_NOTE, SIXTEENTH, SIXTY_FOURTH, THIRTY_SECOND, ticks_to_settle
from gen2smw.score.placed_note import PlacedNote

# How much of a note sounds with q0 to q7, in 256ths, from AddmusicK's main.asm
GATES = 0x33, 0x66, 0x80, 0x99, 0xB3, 0xCC, 0xE6, 0xFF
SPLIT_FROM = 128  # ticks; AddmusicK splits a note from this length on, into parts of LONGEST_NOTE
GRIDS = SIXTEENTH, THIRTY_SECOND, SIXTY_FOURTH, 1  # where notes end, plainest first
TRIPLET_GRIDS = 16, 8, 4, 1  # the same for notes of a triplet
THIRDS = 4, 8  # ticks after a sixteenth; only notes of a triplet start there
# Seconds. AddmusicK reads all notes of a tick before it starts them, so each other one makes a note this much later,
# and shorter (measured).
START_DELAY = 0.0014
INSTRUMENT_DELAY = 0.001  # the same for each one that sets another instrument
FAINT = 1 / 3  # how much it counts that a note's ring ends too early, compared with when the note is let go
CLOSE = 0.2  # of a note's length; if a short one is further off than that, it's too loud or too soft
FILL = 0  # stands for as long as there is room: up to the next note or the end of a bar


class Length(NamedTuple):
    """How a note is written."""

    ticks: int
    gate: int
    rest: int = 0  # as in Event


class _Option(NamedTuple):
    """A gate and a length that a note can have."""

    gate: int
    length: int  # ticks, or FILL


_Options = dict[_Option, int]  # how many ticks each one is
_Bar = list[int]  # the indexes of its notes


class _Fit(NamedTuple):
    """What a note can have."""

    options: _Options
    close: list[_Option]  # those that are CLOSE


@dataclass(frozen=True)
class _Group:
    """Notes that should get the same length, and the options that suit them all."""

    indexes: list[int]  # of the notes
    options: _Options
    close: Counter[_Option]  # for how many of the notes each one is CLOSE


def choose_lengths(notes: list[PlacedNote], bar: int) -> list[Length]:
    """A length and gate for every note."""
    groups = _group(notes, bar)
    lengths: dict[int, Length] = {}
    for instrument in {note.instrument for note in notes}:
        left = [group for group in groups if notes[group.indexes[0]].instrument == instrument]
        while left:
            gate = _most_common_gate(left)
            lengths |= _lengths_with(gate, [group for group in left if gate in _gates(group)])
            left = [group for group in left if gate not in _gates(group)]
    together = _let_go_together(notes, [lengths[index] for index in range(len(notes))])
    return [_with_rest(note, length, bar) for note, length in zip(notes, together)]


def _let_go_together(notes: list[PlacedNote], lengths: list[Length]) -> list[Length]:
    """A note that is held into the loop from the intro and from the loop's end gets the same length both times."""
    held = {note.channel: length for note, length in zip(notes, lengths) if length.ticks > note.seam}
    return [held[note.channel] if length.ticks > note.seam else length for note, length in zip(notes, lengths)]


def _with_rest(note: PlacedNote, length: Length, bar: int) -> Length:
    """The same with a rest that goes on past the bar line, if its ring would be cut off too soon there."""
    cut = min(note.rings, note.room) - _ringing_until(note, *length[:2], bar)
    rest = _rest(note, *length[:2], bar, goes_on=True)
    is_longer = rest > _rest(note, *length[:2], bar)
    return length._replace(rest=int(rest)) if is_longer and FAINT * cut > note.frame / note.tick else length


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
    """The gate that suits the most notes. If there's a tie, the one that is close for more of them, or the highest."""
    votes: Counter[int] = Counter()
    close: Counter[int] = Counter()
    for group in groups:
        for gate in _gates(group):
            votes[gate] += len(group.indexes)
            close[gate] += max(group.close[option] for option in group.options if option.gate == gate)
    return max(votes, key=lambda gate: (votes[gate], close[gate], gate))


def _most_common_option(gate: int, groups: list[_Group]) -> _Option:
    """The option that suits the most notes.

    If there's a tie, it's the one that is close for more of them, the one without a rest after it, or the longest.
    """
    votes: Counter[_Option] = Counter()
    close: Counter[_Option] = Counter()
    for group in groups:
        for option in group.options:
            if option.gate == gate:
                votes[option] += len(group.indexes)
                close[option] += group.close[option]
    return max(votes, key=lambda option: (votes[option], close[option], option.length == FILL, option.length))


def _group(notes: list[PlacedNote], bar: int) -> list[_Group]:
    """Group the notes that are in the same place in bars that are the same.

    A frame more or less would otherwise hide the repeats.
    """
    delays = _start_delays(notes)
    fits = [_fitting_options(note, bar, delays[note.start]) for note in notes]
    groups = []
    for bars in _same_bars(notes, bar):
        while bars:
            merged, bars = _merge(bars, fits)
            groups += merged
    return groups


def _start_delays(notes: list[PlacedNote]) -> dict[int, float]:
    """How many seconds later than usual the notes on each tick start."""
    delays: dict[int, float] = {}
    instruments: dict[int, int] = {}  # by channel
    for note in sorted(notes, key=lambda note: note.start):
        is_other = instruments.get(note.channel) != note.instrument
        later = delays[note.start] + START_DELAY if note.start in delays else 0.0
        delays[note.start] = later + INSTRUMENT_DELAY * is_other
        instruments[note.channel] = note.instrument
    return delays


def _same_bars(notes: list[PlacedNote], bar: int) -> list[list[_Bar]]:
    """The bars that have the same notes, together."""
    bars: dict[tuple[int, int], _Bar] = {}
    for index, note in enumerate(notes):
        bars.setdefault((note.channel, note.start // bar), []).append(index)
    same: dict[tuple, list[_Bar]] = {}
    for indexes in bars.values():
        bar_notes = [notes[index] for index in indexes]
        content = tuple((note.start % bar, note.instrument, note.pitch, note.slides, note.volume, note.swells, note.sides)
                        for note in bar_notes)
        same.setdefault(content, []).append(indexes)
    return list(same.values())


def _merge(bars: list[_Bar], fits: list[_Fit]) -> tuple[list[_Group], list[_Bar]]:
    """Merge the first bar with all others that can have the same lengths. Returns its notes, and the other bars."""
    first, *others = bars
    groups = [_Group([index], fits[index].options, Counter(fits[index].close)) for index in first]
    left = []
    for indexes in others:
        shared = [dict(group.options.items() & fits[index].options.items()) for group, index in zip(groups, indexes)]
        if all(shared):
            groups = [_Group([*group.indexes, index], both, group.close + Counter(fits[index].close))
                      for group, index, both in zip(groups, indexes, shared)]
        else:
            left.append(indexes)
    return groups, left


def _fitting_options(note: PlacedNote, bar: int, delay: float) -> _Fit:
    """The plainest lengths that end within a frame of the game's, or else the closest ones.

    If there are none because a bar line cuts off its ring, the rest after it goes on past that. `delay` is how many
    seconds later than usual the note starts.
    """
    frame, late = note.frame / note.tick, delay / note.tick
    room = _room(note, max(min(note.wanted, note.lasts), note.rings) - frame + late, bar)
    # Being late only makes a note shorter if that's so much that it doesn't get lost in the rounding.
    late = late if late > frame / 2 else 0.0
    wanted, lasts, rings = min(note.wanted, note.lasts) + late, note.lasts + late, min(note.rings, note.room)
    grids = TRIPLET_GRIDS if _is_in_triplet(note) else GRIDS
    for goes_on, grid in product((False, True) if note.rings else (False,), grids):
        options = _options_ending_on(grid, note, room)
        tied = {ticks: _tied(note, ticks) for ticks in {*options.values()}}
        errors = {option: max(abs(min(tied[ticks] + key_off(ticks - tied[ticks], option.gate), lasts) - wanted),
                              FAINT * (rings - _ringing_until(note, ticks, option.gate, bar, goes_on)))
                  for option, ticks in options.items()}
        closest = min(errors.values())
        if closest <= frame:
            break
    return _Fit({option: options[option] for option, error in errors.items() if error <= max(frame, closest)},
                [option for option, error in errors.items() if error <= min(frame, CLOSE * wanted)])


def _is_in_triplet(note: PlacedNote) -> bool:
    """Whether this note or the next one is on a third of a sixteenth."""
    return note.start % SIXTEENTH in THIRDS or (note.start + note.room) % SIXTEENTH in THIRDS


def _room(note: PlacedNote, shortest: float, bar: int) -> int:
    """Ticks to the next note, or to the end of a bar if the note doesn't have to go past it."""
    bar_end = bar - note.start % bar
    more_bars = math.ceil(max(shortest - bar_end, 0) / bar)
    return min(note.room, bar_end + more_bars * bar)


def _options_ending_on(grid: int, note: PlacedNote, room: int) -> _Options:
    """Every gate with every length that ends on a multiple of `grid` ticks or fills the room."""
    settled = note.slides[-1].at + ticks_to_settle(note.slides) if note.slides else 0
    shortest = max([settled, note.last_change + 1, *(swell.at + swell.ticks for swell in note.swells)])
    ends = range(grid - note.start % grid, room + 1, grid)
    lengths = {FILL: room} | {length: length for length in ends if length >= shortest}
    # A note that rests after a fifth of its length is a shorter note, unless it still rings.
    return {_Option(gate, length): ticks for gate in range(len(GATES)) for length, ticks in lengths.items()
            if gate > 0 or note.slides or note.swells or note.rings or length == FILL}


def _tied(note: PlacedNote, length: int) -> float:
    """The tick from where the gate of a note counts: after its last tie, which comes with a bend or where it loops."""
    return max(note.seam, _last_tie(note, length)) if length > note.seam else _last_tie(note, length)


def _ringing_until(note: PlacedNote, length: int, gate: int, bar: int, goes_on: bool = False) -> int:
    """The tick where a note with a release is cut off. The gate also counts for the rest after it."""
    rest = _rest(note, length, gate, bar, goes_on)
    return length + key_off(rest, gate) if rest else length


def _rest(note: PlacedNote, length: int, gate: int, bar: int, goes_on: bool = False) -> int:
    """How long the rest after a note is: up to the next bar line, or if it `goes_on`, the one where the ring is over.

    If the note ends on a bar line there's none, because a phrase can start there and set the next instrument before it.
    """
    most = note.room - length
    rest = min(-(note.start + length) % bar, most)
    while goes_on and rest < most and length + key_off(rest, gate) < note.rings:
        rest = min(rest + bar, most)
    return rest


def _last_tie(note: PlacedNote, length: int) -> int:
    """The tick where the last tie of a note is written, or 0 if there's none."""
    slides = () if _is_one_length(note, length) else note.slides
    last_slide = slides[-1].at if slides else 0
    last_change = max([note.last_change, *(change.tick for change in note.tempos if change.tick < length)])
    if slides and last_slide >= last_change and slides[-1].has_command and length - last_slide > LONGEST_NOTE:
        return last_slide + LONGEST_NOTE  # the slide is written after this much of it
    return max(last_slide, last_change)


def _is_one_length(note: PlacedNote, length: int) -> bool:
    """Whether a note that bends is still written as one length: it slides once, by whole semitones."""
    if len(note.slides) != 1 or length > LONGEST_NOTE:
        return False
    slide = note.slides[0]
    return slide.ticks > 0 and slide.pitch % 1 == note.pitch % 1


def key_off(length: int, gate: int) -> int:
    """Ticks until AddmusicK lets go of a note. If it splits it, the gate only counts for the last part."""
    last = length if length < SPLIT_FROM else (length - 1) % LONGEST_NOTE + 1
    return length - last + max(last * GATES[gate] >> 8, 1)
