"""Follow the six FM voices. A burst of register writes describes one audible state."""

from dataclasses import dataclass, replace

from . import ym2612 as ym
from .sn76489 import Waveform
from .vgm import Command, Log, UNHEARD
from .ym2612 import Patch, Speakers


@dataclass(frozen=True)
class Note:
    voice: int
    start: int
    end: int
    patch: Patch | Waveform
    octave: int
    pitches: tuple[tuple[int, float], ...]  # log time and Hz
    volumes: tuple[tuple[int, int], ...]  # log time and carrier attenuation
    sides: tuple[tuple[int, Speakers], ...]
    lfo: int
    since: int = 0  # log time since the key-on, for a sound that the chip strikes again by itself


def key_voice(value: int) -> int:
    return (value & 3) + 3 * (value >> 2 & 1)


def _add(path, time, value):
    return path if path[-1][1] == value else (*path, (time, value))


class Voice:
    def __init__(self, number: int, speed: float):
        self.number = number
        self.speed = speed
        self.registers = [0] * 256
        self.registers[ym.PANNING] = Speakers.BOTH
        self.pitch = (0, 0.0)
        self.keys = self.lfo = 0
        self.held = None
        self.notes = []
        self.covered = False
        self.pending = None

    def settle(self, time):
        """Keep the final settings of a burst, ignoring setup just before key-off."""
        if self.pending is None or time - self.touched < UNHEARD:
            return
        start, self.pending = self.pending, None
        patch, volume = ym.read_patch(self.registers, 0, self.keys)
        side = ym.read_speakers(self.registers[ym.PANNING])
        octave, hz = self.pitch
        note = self.held
        if not side or not hz or volume == ym.SILENT_ATTENUATION:
            self.stop(start)
        elif note is None or patch != note.patch:
            self.stop(start)
            self.held = Note(self.number, start, start, patch, octave, ((start, hz),),
                             ((start, volume),), ((start, side),), self.lfo)
        else:
            self.held = replace(note, pitches=_add(note.pitches, start, hz),
                                volumes=_add(note.volumes, start, volume), sides=_add(note.sides, start, side))

    def touch(self, time):
        if self.keys and not self.covered:
            if self.pending is None:
                self.pending = time
            self.touched = time

    def stop(self, time):
        if self.held:
            self.notes.append(replace(self.held, end=time))
            self.held = None
        self.pending = None

    def write(self, time, register, value):
        self.settle(time)
        if register == ym.KEY:
            self.keys = value >> 4
            if not self.keys:
                self.stop(time)
        elif register == ym.DAC_ON:
            self.covered = bool(value & 0x80)
            if self.covered:
                self.stop(time)
        elif register == ym.LFO:
            self.lfo = value
        else:
            if ym.OPERATOR_REGISTERS.start <= register < ym.OPERATOR_REGISTERS.stop:
                value = ym.heard_bits(register, value)
            self.registers[register] = value
            if register == ym.PITCH_LOW:
                octave, hz = ym.read_pitch(self.registers, 0)
                self.pitch = octave, hz * self.speed
        self.touch(time)


def read(log: Log) -> list[Note]:
    voices = [Voice(i, log.speed) for i in range(6)]
    for time, port, register, value in log.commands:
        if port > 1:
            continue
        if register >= ym.OPERATOR_REGISTERS.start:
            place = register & 3
            if place < 3:
                voices[3 * port + place].write(time, register - place, value)
        elif port == 0:
            if register == ym.KEY and value & 3 != 3:
                voices[key_voice(value)].write(time, register, value)
            elif register == ym.DAC_ON:
                voices[ym.DRUM_VOICE].write(time, register, value)
            elif register == ym.LFO:
                for voice in voices:
                    voice.write(time, register, value)
    for voice in voices:
        voice.settle(log.length)
        voice.stop(log.length)
    return [note for voice in voices for note in voice.notes]


def strike(commands, time, note, attenuation):
    # The chip's tremolo stays on, because without it the operators that have it stay at their quietest.
    writes = [(ym.LFO, note.lfo), *ym.patch_writes(replace(note.patch, vibrato=0), attenuation, 0),
              *ym.pitch_writes(note.octave, note.pitches[0][1], 0), (ym.KEY, note.patch.started << 4)]
    commands.extend(Command(time, 0, reg, value) for reg, value in writes)
