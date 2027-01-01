"""Read the square waves and noise, including the pitch clock shared by voices three and four."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby, pairwise

from . import sn76489
from .fm import Note
from .sn76489 import NOISE_VOICE, PITCH, SILENT, THIRD_SQUARE, VOLUME, Waveform
from .vgm import FRAME, SQUARE, Log
from .ym2612 import Speakers

SETUP = 64  # 1.5 ms: games set up the next note this long before starting it
ATTACK = 3  # steps; when the volume jumps up this far, it's a new note
SWELL = 2 * FRAME  # a volume that goes up again this soon is still the same attack
HELD = 3 * FRAME  # what is held this long isn't part of a slide or a fade
RELEASE = 6 * FRAME  # a fade at the end of a note that is no longer than this is only the note being let go
RELEASED = 3  # steps; half as loud, which counts as the end of a note that is let go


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

    def note(self):
        changes = [next(g) for _, g in groupby(self.states, key=lambda s: s.volume)]
        # A short fall after a steady hold ends the note at half amplitude.
        end = self.end
        for before, after in reversed(list(pairwise(changes))):
            if self.end - after.time > RELEASE:
                break
            if after.time - before.time >= HELD:
                end = next((s.time for s in changes if s.time >= after.time
                            and s.volume >= before.volume + RELEASED), self.end)
                break
        volumes = tuple((s.time, s.volume) for s in changes if s.time < end)
        pitches = tuple((s.time, hz) for hz, group in groupby(self.states, key=lambda s: s.hz)
                        if (s := next(group)).time < end)
        return Note(self.voice, self.start, end, self.waveform, 0, pitches, volumes, ((self.start, Speakers.BOTH),), 0)


def read(log: Log) -> list[Note]:
    return [note.note() for voice, states in _states(log).items()
            for note in _split(voice, _heard(states), log.length) if note.end > note.start]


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
    is_other_pitch = abs(12 * math.log2(state.hz / before.hz)) > 0.5
    since = next((after.time for after, one in pairwise(reversed(current)) if one.hz != after.hz), current[0].time)
    until = next((one.time for one in states if one.hz != state.hz), end)
    return is_flat and is_other_pitch and min(state.time - since, until - state.time) >= HELD
