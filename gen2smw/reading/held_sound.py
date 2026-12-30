"""Tell apart what a game does to a sound while it's held: its volume, speakers, vibrato, and the instrument itself."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from typing import NamedTuple, TypeVar

from gen2smw.reading import ym2612
from gen2smw.reading.vgm import RATE, UNHEARD
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import CARRIERS, SILENT_ATTENUATION, Patch, Pitch, Speakers

SAME_LEVEL = 2  # steps that an operator you hear may get louder or softer than the others without a new instrument
SAME_TONE = 1  # the same for one that you don't hear, which changes the tone
SAME_APART = 0.15  # semitones that an operator's pitch may move away from the others
SAME_SPEED = 1.3  # times that a vibrato or tremolo may get faster or slower. Often it's because another voice needs that
SAME_DEPTH = 1.4  # times that a vibrato may get deeper
CLEAR_VIBRATO = 10  # cents; it doesn't matter when a smaller one starts or stops
CLEAR_TREMOLO = 2  # the same for a tremolo: the first of the chip's three depths is only 1.4 dB
SHORTEST_VIBRATO = 0.08 * RATE  # you can't tell anything shorter

Volumes = tuple[tuple[int, int], ...]  # log steps after a note's start, and how many steps softer it is from then on
Sides = tuple[tuple[int, Speakers], ...]  # the same for its speakers
LaterVibratos = tuple[tuple[int, Vibrato | None], ...]  # when the game starts or changes one, or None if it stops
_Value = TypeVar("_Value")


class State(NamedTuple):
    """How the registers have a voice sound from some log step on, while it's held."""

    time: int
    patch: Patch
    attenuation: int
    lfo: int
    speakers: Speakers
    hz: float
    operator_pitches: tuple[Pitch, ...] = ()
    struck: int = 0  # the operators that start again then, as the bits in KEY

    @property
    def is_silent(self) -> bool:
        return self.attenuation >= SILENT_ATTENUATION or not self.speakers


class Change(NamedTuple):
    """Another instrument that a held note goes on with."""

    after: int  # log steps after the key was pressed
    patch: Patch
    lfo: int
    operator_pitches: tuple[Pitch, ...] = ()  # as if the note still had its first pitch
    struck: int = 0  # as in State
    softer: int = 0  # than the note at its loudest, in steps of a note's attenuation


class HeldSound(NamedTuple):
    """What a note's states come down to. These are fields of a Note."""

    start: int
    end: int
    patch: Patch
    attenuation: int
    lfo: int
    speakers: Speakers
    operator_pitches: tuple[Pitch, ...]
    own_vibrato: Vibrato | None = None
    later_vibratos: LaterVibratos = ()
    volumes: Volumes = ()
    sides: Sides = ()
    changes: tuple[Change, ...] = ()
    since: int = 0


def chip_vibrato(patch: Patch, lfo: int) -> Vibrato | None:
    """The vibrato that the chip makes for a voice."""
    speed, depth = lfo & 7, ym2612.VIBRATO_DEPTHS[patch.vibrato]
    if not lfo & ym2612.LFO_ON or not depth or speed >= len(ym2612.VIBRATO_SPEEDS):
        return None
    hz = ym2612.VIBRATO_SPEEDS[speed]
    return Vibrato(hz, depth, 0.5 / hz)  # AddmusicK's starts by going up, and this one doesn't


def is_too_fast(lfo: int) -> bool:
    """Whether the LFO is on, but so fast that you can't hear it as vibrato."""
    return bool(lfo & ym2612.LFO_ON) and lfo & 7 >= len(ym2612.VIBRATO_SPEEDS)


def playable_lfo(patch: Patch, lfo: int, slower: int) -> int:
    """The LFO for a voice's vibrato. AddmusicK can't play one that is too fast, so then it's the last `slower` one.

    All voices share the LFO, so some games speed it up for one of them, and the others only shake faster for a moment.
    """
    return slower if slower and is_too_fast(lfo) and not _tremolo_hz(patch, lfo) else lfo


def is_like(patch: Patch, lfo: int, other: int) -> bool:
    """Whether you can't tell two LFOs apart in a voice."""
    is_other_tremolo = _is_further(_tremolo_hz(patch, lfo), _tremolo_hz(patch, other), SAME_SPEED)
    return not is_other_tremolo and not _are_different(chip_vibrato(patch, lfo), chip_vibrato(patch, other))


def read_held_sound(states: list[State], end: int) -> HeldSound:
    """Everything about a note with these states but its pitch. It's silent if it never sounds."""
    pressed = states[0].time
    while len(states) > 1 and states[1].time - pressed < UNHEARD:
        now = states[1]._replace(time=pressed, struck=0)
        is_same = is_like(now.patch, states[0].lfo, now.lfo)
        states = [now._replace(lfo=states[0].lfo) if is_same else now, *states[2:]]
    heard = [index for index, state in enumerate(states) if not state.is_silent]
    if len(states) == 1 or not heard:
        _, patch, attenuation, lfo, speakers, _, operator_pitches, _ = states[0]
        return HeldSound(pressed, end, patch, attenuation, lfo, speakers, operator_pitches)
    end = states[heard[-1] + 1].time if heard[-1] + 1 < len(states) else end
    first = states[heard[0]]
    unheard = [first._replace(time=state.time, struck=0) for state in states[:heard[0]]]
    states = _with_one_release(_without_unheard([*unheard, *states[heard[0]:heard[-1] + 1]]))

    vibratos, own, later = _vibratos(states, first.time, end), None, ()
    if len(vibratos) > 1:
        (_, own), *others = vibratos
        later = tuple(others)
    states = [_with(state, vibrato=states[0].patch.vibrato) for state in states]
    sounding = [state for state in states if state.time >= first.time]
    attenuation = min(state.attenuation for state in sounding)
    volumes = [(state.time - first.time, SILENT_ATTENUATION if state.is_silent else state.attenuation - attenuation)
               for state in sounding]
    sides = [(state.time - first.time, state.speakers) for state in sounding if not state.is_silent]
    return HeldSound(first.time, end, states[0].patch, attenuation, first.lfo, first.speakers,
                     first.operator_pitches, own, later, _if_it_changes(volumes), _if_it_changes(sides),
                     _changes(states, first.hz), first.time - pressed)


def _without_repeats(values: Sequence[tuple[int, _Value]]) -> tuple[tuple[int, _Value], ...]:
    """Times with values, without those where the value stays the same."""
    return (*values[:1], *(after for before, after in pairwise(values) if after[1] != before[1]))


def _if_it_changes(values: Sequence[tuple[int, _Value]]) -> tuple[tuple[int, _Value], ...]:
    different = _without_repeats(values)
    return different if len(different) > 1 else ()


def _vibratos(states: list[State], start: int, end: int) -> list[tuple[int, Vibrato | None]]:
    """The vibrato that the chip makes from the start on, and those after it that are clearly different."""
    each = [(max(state.time, start), chip_vibrato(state.patch, state.lfo)) for state in states]
    vibratos: list[tuple[int, Vibrato | None]] = []
    for (time, vibrato), (until, _) in pairwise([*each, (end, None)]):
        if until - time < SHORTEST_VIBRATO and len(each) > 1:
            continue
        if not vibratos:
            vibratos.append((start, vibrato))
        elif _are_different(vibratos[-1][1], vibrato):
            vibratos.append((time, vibrato))
    return vibratos or each[:1]


def _are_different(vibrato: Vibrato | None, other: Vibrato | None) -> bool:
    """Whether you can tell two vibratos apart."""
    if max(one.cents if one else 0 for one in (vibrato, other)) < CLEAR_VIBRATO:
        return False
    return not vibrato or not other or _is_further(vibrato.hz, other.hz, SAME_SPEED) or _is_further(
        vibrato.cents, other.cents, SAME_DEPTH)


def _is_further(one: float, other: float, times: float) -> bool:
    """Whether one of two numbers is more than so many times the other."""
    return max(one, other) > times * min(one, other)


def _with(state: State, **settings: int) -> State:
    """The state with other settings in its patch."""
    return state._replace(patch=replace(state.patch, **settings))


def _without_unheard(states: list[State]) -> list[State]:
    """The states without the instruments that are set while nobody hears them, and what the LFO doesn't use."""
    for index, (before, state) in enumerate(pairwise(states), 1):
        if state.is_silent:
            states[index] = state._replace(patch=before.patch, operator_pitches=before.operator_pitches)
    tremolos = [state.patch.tremolo if _tremolo_hz(state.patch, state.lfo) else 0 for state in states]
    if len({*tremolos}) == 1:
        tremolos = [states[0].patch.tremolo] * len(states)
    return [_with(state, tremolo=tremolo) for state, tremolo in zip(states, tremolos)]


def _tremolo_hz(patch: Patch, lfo: int) -> float:
    """How fast the chip changes the volume of a voice's operators, or 0 if you don't hear that."""
    is_on = lfo & ym2612.LFO_ON and patch.tremolo >= CLEAR_TREMOLO and patch.has_tremolo_on
    return ym2612.LFO_SPEEDS[lfo & 7] if is_on else 0.0


def _has_other_tremolo(state: State | Change, other: State | Change) -> bool:
    return _is_further(_tremolo_hz(state.patch, state.lfo), _tremolo_hz(other.patch, other.lfo), SAME_SPEED)


def _with_one_release(states: list[State]) -> list[State]:
    """The states with the attacks of the first one and the releases of the last one, if they have the same operators.

    A new attack comes too late, and until the note is let go it doesn't matter how fast it fades then.
    """
    if any(state.struck or state.patch.started != states[0].patch.started for state in states):
        return states
    first, last = states[0].patch, states[-1].patch
    return [_with(state, operators=tuple(ym2612.with_attack_and_release(*settings) for settings in
                                         zip(state.patch.operators, first.operators, last.operators)))
            for state in states]


def _changes(states: list[State], hz: float) -> tuple[Change, ...]:
    """Where the instrument becomes another one that you can tell from the one before. `hz` is the note's pitch."""
    changes = [Change(0, states[0].patch, states[0].lfo)]
    for state in states[1:]:
        before = changes[-1]
        if state.struck or _has_other_tremolo(before, state) or not _sounds_alike(before.patch, state.patch):
            pitches = tuple(moved_pitch(pitch, hz / state.hz) for pitch in state.operator_pitches)
            changes.append(Change(state.time - states[0].time, state.patch, state.lfo, pitches, state.struck))
    return tuple(changes[1:])


def moved_pitch(pitch: Pitch, times: float) -> Pitch:
    """A pitch that is so many times as high, in the octave setting that suits it."""
    octave, hz = pitch
    return min(max(octave + round(math.log2(times)), 0), 7), hz * times


def _sounds_alike(patch: Patch, other: Patch) -> bool:
    """Whether you can't tell two instruments apart while a note is held."""
    if replace(patch, operators=(), apart=()) != replace(other, operators=(), apart=()):
        return False
    if patch.started != other.started or len(patch.apart) != len(other.apart):
        return False
    if any(abs(one - two) > SAME_APART for one, two in zip(patch.apart, other.apart)):
        return False
    place = ym2612.OPERATOR_REGISTERS.index(ym2612.ATTENUATION)
    for number, (one, two) in enumerate(zip(patch.operators, other.operators)):
        near = SAME_LEVEL if number in CARRIERS[patch.algorithm] else SAME_TONE
        if one and (abs(one[place] - two[place]) > near or one[:place] + one[place + 1:] != two[:place] + two[place + 1:]):
            return False
    return True
