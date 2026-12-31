"""Read the notes of the square-wave chip from a log.

The chip doesn't know about notes. The game only sets each voice's pitch and volume, and it shapes a note by
changing the volume a little on every frame. So a note starts where the volume jumps up, and how the volume goes on
from there is part of the instrument, like an FM patch.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import groupby, pairwise
from statistics import median

import numpy as np

from gen2smw.reading import sn76489
from gen2smw.reading.fm_notes import Note, Pitches, midi
from gen2smw.reading.sn76489 import (
    NOISE_VOICE, PITCH, SILENT, THIRD_SQUARE, VOLUME, VOLUMES, Shape, SquarePatch, Waveform,
)
from gen2smw.reading.square_samples import first_sample
from gen2smw.reading.vgm import FRAME, RATE, SQUARE, UNHEARD, Log

SETUP = 64  # 1.5 ms: games set up the next note this long before starting it
ATTACK = 3  # steps; when the volume jumps up this far, it's a new note
SWELL = 2 * FRAME  # a volume that goes up again this soon is still the same attack
HELD = 3 * FRAME  # what is held this long isn't part of a slide or a fade
RELEASE = 6 * FRAME  # a fade at the end of a note that is no longer than this is only the note being let go
RELEASED = 3  # steps; half as loud, which counts as the end of a note that is let go
SLACK = FRAME + UNHEARD  # how much two notes of an instrument may differ in timing
NOTICED = 1.5  # dB; about what listeners notice in one note of a melody (Friberg & Sundberg)
MOMENT = round(0.03 * RATE)  # how long the loudest moment of a note lasts


@dataclass(frozen=True)
class _State:
    """What a voice does from some time on."""

    time: int
    waveform: Waveform
    hz: float
    volume: int  # in steps below full; SILENT if nobody hears it
    pitch_set: int  # when the game last set the pitch, even if that didn't change it


@dataclass(frozen=True)
class _Played:
    """A note as the game plays it."""

    voice: int
    states: tuple[_State, ...]
    end: int

    @property
    def start(self) -> int:
        return self.states[0].time

    @property
    def waveform(self) -> Waveform:
        return self.states[0].waveform

    @property
    def attenuation(self) -> int:
        """How loud it gets, in steps below full."""
        return min(state.volume for state in self.states)

    @property
    def shape(self) -> Shape:
        return tuple((state.time - self.start, state.volume - self.attenuation) for state in self._changes("volume"))

    @property
    def pitches(self) -> Pitches:
        return tuple((state.time, state.hz) for state in self._changes("hz"))

    def _changes(self, name: str) -> Iterator[_State]:
        """The first state, and each one where something changes."""
        return (next(same) for _, same in groupby(self.states, key=lambda state: getattr(state, name)))


def read(log: Log) -> list[Note]:
    """All notes. Those of the same instrument have the same patch."""
    played = [part for voice, states in _states(log).items()
              for note in _split(voice, _heard(states), log.length) for part in _without_release(note)]
    return [Note(note.voice, note.start, note.end, note.pitches, octave=0, lfo=0, attenuation=note.attenuation,
                 patch=SquarePatch(note.waveform, shape))
            for shape, notes in _instruments(played) for note in notes]


def _states(log: Log) -> dict[int, list[_State]]:
    """Everything that each voice does."""
    registers = [0] * sn76489.REGISTERS
    for voice in sn76489.VOICES:
        registers[sn76489.register_of(voice, VOLUME)] = SILENT
    states = {voice: [_State(0, *sn76489.read_sound(registers, voice), SILENT, -SWELL)] for voice in sn76489.VOICES}
    for time, port, register, value in log.commands:
        if port != SQUARE:
            continue
        registers[register] = value
        changed, kind = sn76489.voice_and_kind(register)
        noise_too = (changed, kind) == (THIRD_SQUARE, PITCH) and sn76489.noise_follows(registers)
        for voice in (changed, NOISE_VOICE) if noise_too else (changed,):
            waveform, ntsc_hz = sn76489.read_sound(registers, voice)
            hz = ntsc_hz * log.speed
            volume = SILENT if hz > sn76489.HIGHEST else registers[sn76489.register_of(voice, VOLUME)]
            pitch_set = time if kind == PITCH else states[voice][-1].pitch_set
            states[voice].append(_State(time, waveform, hz, volume, pitch_set))
    return states


def _heard(states: list[_State]) -> list[_State]:
    """Leave out what is only set for a moment, while the game sets up the next note.

    Samples are on waves that are too high to hear, so they're silent here.
    """
    changes = [state.time for before, state in pairwise(states) if state.volume != before.volume]
    start = first_sample(changes)
    if start is not None:
        raise ValueError(f"the square-wave chip plays a sample with the volume of a note at {start / RATE:.2f} s, "
                         "which isn't supported")
    return [state for state, after in pairwise(states) if after.time - state.time > SETUP] + states[-1:]


def _split(voice: int, states: list[_State], end: int) -> Iterator[_Played]:
    """Find the notes in what a voice does."""
    current: list[_State] = []
    for index, state in enumerate(states):
        if current and (state.volume == SILENT or _is_new_note(current, states[index:], end)):
            yield _Played(voice, tuple(current), state.time)
            current = []
        if state.volume != SILENT:
            current.append(state)
    if current:
        yield _Played(voice, tuple(current), end)


def _is_new_note(current: list[_State], states: list[_State], end: int) -> bool:
    """Whether the first of some states starts a new note. `current` is the note until then."""
    before, state = current[-1], states[0]
    if state.waveform != before.waveform:
        return True
    if state.volume < before.volume:
        was_rising = len(current) == 1 or before.volume < current[-2].volume
        if was_rising and state.time - before.time < SWELL:
            return False
        sets_pitch = state.pitch_set > before.time and state.pitch_set - before.pitch_set > SWELL
        return sets_pitch or before.volume - state.volume >= ATTACK
    # If the volume never changes, the only sign of a new note is its pitch.
    is_flat = {one.volume for one in current} == {state.volume}
    is_other_pitch = abs(midi(state.hz) - midi(before.hz)) > 0.5
    since = next((after.time for after, one in pairwise(reversed(current)) if one.hz != after.hz), current[0].time)
    until = next((one.time for one in states if one.hz != state.hz), end)
    return is_flat and is_other_pitch and min(state.time - since, until - state.time) >= HELD


def _without_release(note: _Played) -> list[_Played]:
    """Take off the fade that some games add when they let go of a note.

    How long a note is held isn't part of its instrument, so a fade after that can't be either. A short one is left
    out, and a long one is a note of its own.
    """
    steps = [*_with_ends(note.shape, note.end - note.start)]
    held = max((index for index, (time, until, _) in enumerate(steps) if until - time >= HELD), default=None)
    if held is None or steps[-1][2] < steps[held][2] + RELEASED:
        return [note]
    fades_from = note.start + steps[held][1]
    kept = tuple(state for state in note.states if state.time < fades_from)
    if note.end - fades_from <= RELEASE:
        return [replace(note, states=kept, end=_released(note, steps[held][2]))]
    return [replace(note, states=kept, end=fades_from),
            replace(note, states=tuple(state for state in note.states if state.time >= fades_from))]


def _released(note: _Played, held_step: int) -> int:
    """When a note is RELEASED. Before that it's held at `held_step`."""
    return next((note.start + time for time, step in note.shape if step >= held_step + RELEASED), note.end)


def _instruments(played: list[_Played]) -> list[tuple[Shape, list[_Played]]]:
    """Group the notes by instrument. Each group has the shape of its longest note, which is the first."""
    groups: list[list[_Played]] = []
    for note in sorted(played, key=lambda note: note.end - note.start, reverse=True):
        for group in sorted(groups, key=len, reverse=True):
            end = _end_as(note, group[0])
            if end:
                group.append(replace(note, end=end))
                break
        else:
            groups.append([note])
    return [instrument for group in groups for instrument in _as_loud(group)]


def _as_loud(notes: list[_Played]) -> list[tuple[Shape, list[_Played]]]:
    """Split a group until no note is clearly louder or softer in the game than with the usual shape of its group.

    The game's timing varies by a frame. A step that is shorter than that can be over in a quarter of the time.
    """
    usual = _usual_shape(notes)
    louder = [_louder(note, usual) for note in notes]
    parts = [[note for note, side in zip(notes, louder) if side == one] for one in (0, -1, 1)]
    parts = [part for part in parts if part]
    if len(parts) == 1:
        return [(usual, notes)]
    return [instrument for part in parts for instrument in _as_loud(part)]


def _louder(note: _Played, shape: Shape) -> int:
    """1 if a note is clearly louder than it would be with another shape, -1 if it's softer, or else 0.

    That takes both its loudest moment and all of it.
    """
    length = note.end - note.start
    apart = 10 * np.log10(_energy(note.shape, note.attenuation, length) / _energy(shape, note.attenuation, length))
    return int(np.sign(apart[0])) if apart.prod() > 0 and abs(apart).min() > NOTICED else 0


def _energy(shape: Shape, attenuation: int, length: int) -> np.ndarray:
    """How much the emulator plays of a note with a shape: in its loudest MOMENT, and in all of it."""
    steps = [(time, step) for time, step in shape if time < length]
    edges = np.array([*(time for time, _ in steps), length], dtype=float)
    power = np.array([VOLUMES[min(attenuation + step, SILENT)] ** 2 for _, step in steps]) + 1e-9
    so_far = np.append(0, np.cumsum(np.diff(edges) * power))
    starts = np.concatenate([edges, edges - MOMENT]).clip(0, max(length - MOMENT, 0))  # it's loudest from or to a change
    moments = np.interp(starts + MOMENT, edges, so_far) - np.interp(starts, edges, so_far)
    return np.array([moments.max(), so_far[-1]])


def _end_as(note: _Played, longer: _Played) -> int | None:
    """When a note ends if it's played by the instrument of a longer one, or None if it isn't."""
    if note.waveform != longer.waveform:
        return None
    steps = [*_with_ends(note.shape, note.end - note.start)]
    for time, until, step in steps:
        there = _steps_between(longer.shape, time + SLACK, until - SLACK)
        if there <= {step} and step in _steps_between(longer.shape, time - SLACK, until + SLACK):
            continue
        fades = steps[-1][1] - time <= RELEASE and all(end - start <= SLACK for start, end, _ in steps if start >= time)
        return _released(note, max(there)) if fades and step > max(there, default=step) else None
    return note.end


def _steps_between(shape: Shape, start: int, end: int) -> set[int]:
    return {step for time, until, step in _with_ends(shape, math.inf) if time <= end and start < until}


def _with_ends(shape: Shape, end: float) -> Iterable[tuple[int, float, int]]:
    """When each step of a shape starts and ends."""
    return ((time, until, step) for (time, step), (until, _) in pairwise([*shape, (end, 0)]))


def _usual_shape(notes: list[_Played]) -> Shape:
    """The shape of the first note, with the median times of all, because the game's timing varies by a frame."""
    shapes = [note.shape for note in notes]
    usual = []
    for index, (_, step) in enumerate(shapes[0]):
        times = [shape[index][0] for shape in shapes if len(shape) > index and shape[index][1] == step]
        usual.append((round(median(times)), step))
    return tuple(usual)
