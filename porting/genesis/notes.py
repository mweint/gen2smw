"""Read the FM notes and instruments from a log.

The YM2612 has six voices of four operators each. A patch is the settings of those operators.
Voice 6 can play drum samples instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from porting.genesis import vgm
from porting.genesis.vgm import RATE, UNHEARD, Log

DRUM_VOICE = 5
OPERATORS = 0, 8, 4, 12  # register offsets of operators 1 to 4
# The operators you hear, by algorithm; the rest only modulate them
CARRIERS = {0: (3,), 1: (3,), 2: (3,), 3: (3,), 4: (1, 3), 5: (1, 2, 3), 6: (1, 2, 3), 7: (0, 1, 2, 3)}
SETUP = 64  # 1.5 ms: games set up the next note this long before starting it
VIBRATO_SPEEDS = 3.98, 5.56, 6.02, 6.37, 6.88, 9.63  # Hz; 48 and 72 are left out, too fast to hear as vibrato
VIBRATO_DEPTHS = 0, 3.4, 6.7, 10, 14, 20, 40, 80  # cents


@dataclass(frozen=True)
class Patch:
    """An FM instrument."""

    algorithm: int
    feedback: int
    vibrato: int
    tremolo: int
    operators: tuple[tuple[int, ...], ...]  # registers 0x30 to 0x90, with the volume taken out


@dataclass(frozen=True)
class Note:
    """Times are in log steps."""

    voice: int
    start: int
    end: int  # key off; the sound still fades after this
    pitches: tuple[tuple[int, float], ...]  # (time, Hz) at the start and at each bend
    octave: int  # the same pitch sounds different in another octave setting
    patch: Patch
    level: int  # volume, in steps of 0.75 dB below full
    lfo: int  # 8 if on, plus the speed

    @property
    def hz(self) -> float:
        return self.pitches[0][1]

    @property
    def vibrato(self) -> tuple[float, float] | None:
        """Hz and cents."""
        speed, depth = self.lfo & 7, VIBRATO_DEPTHS[self.patch.vibrato]
        if not self.lfo & 8 or not depth or speed >= len(VIBRATO_SPEEDS):
            return None
        return VIBRATO_SPEEDS[speed], depth


def midi(hz: float) -> float:
    """MIDI note number, with a fraction."""
    return 69 + 12 * math.log2(hz / 440)


def frequency(number: int, octave: int) -> float:
    """The pitch in Hz of a chip frequency number."""
    return number * vgm.CLOCK / 144 / (1 << (21 - octave))


def read(log: Log) -> list[Note]:
    """All notes, except those cut off before you could hear them."""
    chip = _Chip()
    for command in log.commands:
        chip.write(*command)
    chip.stop(log.length)
    notes, following = [], {}
    for note in sorted(chip.notes, key=lambda n: (n.start, n.voice), reverse=True):
        if following.get(note.voice, math.inf) - note.start >= UNHEARD:
            notes.append(note)
        following[note.voice] = note.start
    return notes[::-1]


class _Chip:
    """Tracks the chip's registers and collects notes."""

    def __init__(self) -> None:
        self.notes: list[Note] = []
        self._registers = [0] * 256, [0] * 256
        self._pitch = [(0, 0.0)] * 6  # octave and Hz
        self._held: dict[int, Note] = {}
        self._changed: dict[int, int] = {}  # when a held note's patch was first touched
        self._drums = False  # whether voice 6 is playing drums
        self._covered = False  # whether a held note is waiting under them
        self._returned = -1  # when one last came back
        self._sampled = -UNHEARD  # when the last drum sample was played

    def write(self, time: int, port: int, register: int, value: int) -> None:
        if port == vgm.SAMPLE:
            self._sampled = time
        elif register >= 0x30:
            self._set(time, port, register, value)
        elif port == 1:
            return
        elif register == vgm.KEY:
            self._key(time, value)
        elif register == vgm.DAC_ON:
            self._switch(time, bool(value & 0x80))
        elif register == vgm.LFO:
            self._registers[0][register] = value
        elif register == vgm.SPECIAL and value & 0xC0:
            raise ValueError(f"voice 3 uses its special mode at {time / RATE:.2f} s, which isn't supported")
        elif register == vgm.DAC and abs(value - 0x80) > 1 and time - self._sampled > UNHEARD:
            # Right after a sample this just ends it, and 0x80 is silence.
            raise ValueError(f"the drum at {time / RATE:.2f} s isn't stored as a sample, which isn't supported")

    def stop(self, time: int) -> None:
        for voice in tuple(self._held):
            self._release(voice, time)

    def _key(self, time: int, value: int) -> None:
        voice, operators = (value & 3) + 3 * (value >> 2 & 1), value >> 4
        if operators not in (0, 15):
            raise ValueError(f"a note at {time / RATE:.2f} s starts only some operators, which isn't supported")
        if voice == DRUM_VOICE and self._drums:
            self._covered = bool(operators)
        elif operators:
            self._press(voice, time)
        else:
            self._release(voice, time)

    def _switch(self, time: int, drums: bool) -> None:
        """Switch voice 6 between drums and notes."""
        if drums and not self._drums:
            self._covered = DRUM_VOICE in self._held
            self._release(DRUM_VOICE, time, replaced=True)
        elif self._drums and not drums and self._covered:
            self._covered, self._returned = False, time
            self._press(DRUM_VOICE, time)
        self._drums = drums

    def _set(self, time: int, port: int, register: int, value: int) -> None:
        if register & 3 == 3:
            return  # not a voice
        voice = (register & 3) + 3 * port
        registers, note = self._registers[port], self._held.get(voice)
        changed = registers[register] != value
        registers[register] = value
        if 0xA0 <= register < 0xA4:  # the high byte only counts once the low one is written
            high = registers[register + 4]
            octave, hz = high >> 3 & 7, frequency((high & 7) << 8 | value, high >> 3 & 7)
            self._pitch[voice] = octave, hz
            if note and hz != note.pitches[-1][1]:
                self._held[voice] = replace(note, pitches=(*note.pitches, (time, hz)))
        elif note and changed and register & 0xF0 != 0xA0:
            self._changed.setdefault(voice, time)

    def _press(self, voice: int, time: int) -> None:
        note, before = self._note(voice, time), self._held.get(voice)
        if before and before.patch == note.patch and before.level == note.level:
            self._changed.pop(voice, None)
            note = replace(before, pitches=before.pitches + note.pitches)  # already on: no new attack
        else:
            # A new patch doesn't restart the note either, but it sounds like it does.
            self._release(voice, time, replaced=True)
        self._held[voice] = note

    def _release(self, voice: int, time: int, replaced: bool = False) -> None:
        if (note := self._held.pop(voice, None)) is None:
            return
        if time - self._changed.pop(voice, time) > SETUP:
            raise ValueError(f"voice {voice + 1} changes its instrument in the middle of a note, "
                             f"just before {time / RATE:.2f} s, which isn't supported")
        # What comes back from under a drum for less than a frame is the end of a note, not a new one.
        end = voice == DRUM_VOICE and note.start == self._returned and time - note.start < vgm.FRAME
        if not end and (not replaced or time - note.start >= UNHEARD):
            moves = (move for move in note.pitches[1:] if move[0] < time - SETUP)
            self.notes.append(replace(note, end=time, pitches=_steady((note.pitches[0], *moves), time)))

    def _note(self, voice: int, time: int) -> Note:
        """The note the registers describe now."""
        port, column = divmod(voice, 3)
        registers = self._registers[port]
        algorithm, feedback = registers[0xB0 + column] & 7, registers[0xB0 + column] >> 3 & 7
        operators = [[registers[row + offset + column] for row in range(0x30, 0xA0, 0x10)] for offset in OPERATORS]
        level = min(operators[i][1] for i in CARRIERS[algorithm])
        for i in CARRIERS[algorithm]:
            operators[i][1] -= level
        extra = registers[0xB4 + column]
        if extra >> 6 != 3:
            raise ValueError(f"voice {voice + 1} is panned at {time / RATE:.2f} s, which isn't supported")
        patch = Patch(algorithm, feedback, extra & 7, extra >> 4 & 3, tuple(map(tuple, operators)))
        octave, hz = self._pitch[voice]
        return Note(voice, time, time, ((time, hz),), octave, patch, level, self._registers[0][vgm.LFO])


def _steady(pitches: tuple[tuple[int, float], ...], end: int) -> tuple[tuple[int, float], ...]:
    """Drop repeated pitches and ones too short to hear."""
    out: list[tuple[int, float]] = []
    for (time, hz), until in zip(pitches, [time for time, _ in pitches[1:]] + [end]):
        if until - time < UNHEARD and until != end:
            continue
        if not out:
            out.append((pitches[0][0], hz))
        elif hz != out[-1][1]:
            out.append((time, hz))
    return tuple(out)
