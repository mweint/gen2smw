"""Read the FM notes and their instruments from a log."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise

from gen2smw.reading import ym2612
from gen2smw.reading.vgm import FRAME, RATE, SAMPLE, UNHEARD, Command, Log
from gen2smw.reading.ym2612 import DRUM_VOICE, Patch

SETUP = 64  # 1.5 ms: games set up the next note this long before starting it

Pitches = tuple[tuple[int, float], ...]  # (time, Hz) at the start and at each bend


@dataclass(frozen=True)
class Note:
    """Times are in log steps."""

    voice: int
    start: int
    end: int  # key off; the sound still fades after this
    pitches: Pitches
    octave: int  # the same pitch sounds different in another octave setting
    patch: Patch
    attenuation: int  # in steps of 0.75 dB below full volume
    lfo: int  # 8 if on, plus the speed

    @property
    def hz(self) -> float:
        return self.pitches[0][1]

    @property
    def vibrato(self) -> tuple[float, float] | None:
        """Hz and cents."""
        speed, depth = self.lfo & 7, ym2612.VIBRATO_DEPTHS[self.patch.vibrato]
        if not self.lfo & 8 or not depth or speed >= len(ym2612.VIBRATO_SPEEDS):
            return None
        return ym2612.VIBRATO_SPEEDS[speed], depth


def midi(hz: float) -> float:
    """MIDI note number, with a fraction."""
    return 69 + 12 * math.log2(hz / 440)


def frequency(midi_note: float) -> float:
    """The pitch in Hz of a MIDI note number."""
    return 440 * 2 ** ((midi_note - 69) / 12)


def read(log: Log) -> list[Note]:
    """All notes, except those cut off before you could hear them."""
    chip = _Chip()
    for command in log.commands:
        chip.run(command)
    chip.stop(log.length)

    heard = []
    next_start: dict[int, int] = {}  # by voice
    for note in sorted(chip.notes, key=lambda note: (note.start, note.voice), reverse=True):
        if next_start.get(note.voice, math.inf) - note.start >= UNHEARD:
            heard.append(note)
        next_start[note.voice] = note.start
    return heard[::-1]


class _Chip:
    """Follows the chip's registers and collects the notes it plays."""

    def __init__(self) -> None:
        self.notes: list[Note] = []
        self._registers = [0] * 256, [0] * 256  # one list per port
        self._lfo = 0
        self._pitch = [(0, 0.0)] * 6  # each voice's octave and Hz
        self._held: dict[int, Note] = {}  # by voice
        self._changed: dict[int, int] = {}  # when a held note's patch was first touched
        self._drums_on = False  # whether voice 6 is playing drums
        self._covered = False  # whether a held note is waiting under them
        self._uncovered_at = -1  # when one last came back
        self._last_sample = -UNHEARD  # when the last drum sample was played

    def run(self, command: Command) -> None:
        time, port, register, value = command
        if port == SAMPLE:
            self._last_sample = time
        elif register >= ym2612.OPERATOR_REGISTERS.start:
            self._write_to_voice(time, port, register, value)
        elif port == 0:
            self._write_to_chip(time, register, value)

    def stop(self, time: int) -> None:
        for voice in tuple(self._held):
            self._release(voice, time)

    def _write_to_chip(self, time: int, register: int, value: int) -> None:
        """Set a register that isn't for one voice only."""
        match register:
            case ym2612.LFO:
                self._lfo = value
            case ym2612.KEY:
                self._press_or_release(time, value)
            case ym2612.DAC_ON:
                self._switch_drums(time, bool(value & 0x80))
            case ym2612.VOICE_3_MODE if value & 0xC0:
                raise ValueError(f"voice 3 uses its special mode at {time / RATE:.2f} s, which isn't supported")
            # Right after a sample this just ends it, and 0x80 is silence.
            case ym2612.DAC if abs(value - 0x80) > 1 and time - self._last_sample > UNHEARD:
                raise ValueError(f"the drum at {time / RATE:.2f} s isn't stored as a sample, which isn't supported")

    def _write_to_voice(self, time: int, port: int, register: int, value: int) -> None:
        place = register & 3
        if place == 3:
            return  # not a voice
        voice = place + 3 * port
        registers = self._registers[port]
        changed = registers[register] != value
        registers[register] = value
        if register == ym2612.PITCH_LOW + place:
            self._set_pitch(time, voice, *ym2612.read_pitch(registers, place))
        elif changed and register not in ym2612.PITCH_REGISTERS and voice in self._held:
            self._changed.setdefault(voice, time)

    def _set_pitch(self, time: int, voice: int, octave: int, hz: float) -> None:
        self._pitch[voice] = octave, hz
        note = self._held.get(voice)
        if note and hz != note.pitches[-1][1]:
            self._held[voice] = replace(note, pitches=(*note.pitches, (time, hz)))

    def _press_or_release(self, time: int, value: int) -> None:
        voice = (value & 3) + 3 * (value >> 2 & 1)
        operators = value >> 4
        if operators not in (0, 0xF):
            raise ValueError(f"a note at {time / RATE:.2f} s starts only some operators, which isn't supported")
        if voice == DRUM_VOICE and self._drums_on:
            self._covered = bool(operators)
        elif operators:
            self._press(voice, time)
        else:
            self._release(voice, time)

    def _switch_drums(self, time: int, drums_on: bool) -> None:
        """Switch voice 6 between drums and notes."""
        if drums_on and not self._drums_on:
            self._covered = DRUM_VOICE in self._held
            self._release(DRUM_VOICE, time, replaced=True)
        elif self._drums_on and not drums_on and self._covered:
            self._covered = False
            self._uncovered_at = time
            self._press(DRUM_VOICE, time)
        self._drums_on = drums_on

    def _press(self, voice: int, time: int) -> None:
        note = self._new_note(voice, time)
        held = self._held.get(voice)
        if held and held.patch == note.patch and held.attenuation == note.attenuation:
            # Already on: no new attack
            self._changed.pop(voice, None)
            self._held[voice] = replace(held, pitches=held.pitches + note.pitches)
        else:
            # A new patch doesn't restart the note either, but it sounds like it does.
            self._release(voice, time, replaced=True)
            self._held[voice] = note

    def _new_note(self, voice: int, time: int) -> Note:
        """The note the registers describe now."""
        port, place = divmod(voice, 3)
        registers = self._registers[port]
        if registers[ym2612.PANNING + place] & ym2612.BOTH_SPEAKERS != ym2612.BOTH_SPEAKERS:
            raise ValueError(f"voice {voice + 1} is panned at {time / RATE:.2f} s, which isn't supported")
        patch, attenuation = ym2612.read_patch(registers, place)
        octave, hz = self._pitch[voice]
        return Note(voice, time, time, ((time, hz),), octave, patch, attenuation, self._lfo)

    def _release(self, voice: int, time: int, replaced: bool = False) -> None:
        """End a voice's note, if it has one. `replaced` is for when another sound cuts it off."""
        note = self._held.pop(voice, None)
        if not note:
            return
        if time - self._changed.pop(voice, time) > SETUP:
            raise ValueError(f"voice {voice + 1} changes its instrument in the middle of a note, "
                             f"just before {time / RATE:.2f} s, which isn't supported")
        length = time - note.start
        if voice == DRUM_VOICE and note.start == self._uncovered_at and length < FRAME:
            return  # what comes back from under a drum this briefly is the end of a note, not a new one
        if replaced and length < UNHEARD:
            return
        self.notes.append(replace(note, end=time, pitches=_heard(note.pitches, time)))


def _heard(pitches: Pitches, end: int) -> Pitches:
    """Leave out pitches that repeat, are too short to hear, or are already for the next note."""
    start = pitches[0][0]
    pitches = pitches[:1] + tuple(bend for bend in pitches[1:] if bend[0] < end - SETUP)
    heard: list[tuple[int, float]] = []
    for (time, hz), (until, _) in pairwise([*pitches, (end, 0.0)]):
        if until - time < UNHEARD and until != end:
            continue
        if not heard:
            heard.append((start, hz))
        elif hz != heard[-1][1]:
            heard.append((time, hz))
    return tuple(heard)
