"""The YM2612, the Genesis's FM sound chip: its registers, and the instruments and pitches they hold.

It has six voices of four operators each. Voices 1 to 3 are on port 0 and voices 4 to 6 on port 1, with the
same registers. Voice 6 can play drum samples instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

CLOCK = 7670453  # Hz, NTSC consoles
DRUM_VOICE = 5  # voices count from 0

# Registers for the whole chip, on port 0
LFO = 0x22
VOICE_3_MODE = 0x27
KEY = 0x28
DAC = 0x2A
DAC_ON = 0x2B

# Registers for each operator: add the operator's offset and the voice's place on its port
OPERATOR_REGISTERS = range(0x30, 0xA0, 0x10)
ATTENUATION = 0x40  # one of the above; in steps of 0.75 dB below full volume
OPERATOR_OFFSETS = 0, 8, 4, 12  # operators 1 to 4

# Registers for each voice: add the voice's place on its port
PITCH_REGISTERS = range(0xA0, 0xB0)
PITCH_LOW = 0xA0
PITCH_HIGH = 0xA4  # only counts once the low one is written
ALGORITHM = 0xB0  # and feedback
PANNING = 0xB4  # and tremolo and vibrato

BOTH_SPEAKERS = 0xC0  # the bits for left and right in PANNING

# The operators you hear, by algorithm; the rest only modulate them
CARRIERS = {0: (3,), 1: (3,), 2: (3,), 3: (3,), 4: (1, 3), 5: (1, 2, 3), 6: (1, 2, 3), 7: (0, 1, 2, 3)}

VIBRATO_SPEEDS = 3.98, 5.56, 6.02, 6.37, 6.88, 9.63  # Hz; 48 and 72 are left out, too fast to hear as vibrato
VIBRATO_DEPTHS = 0, 3.4, 6.7, 10, 14, 20, 40, 80  # cents


@dataclass(frozen=True)
class Patch:
    """An FM instrument."""

    algorithm: int
    feedback: int
    vibrato: int
    tremolo: int
    operators: tuple[tuple[int, ...], ...]  # each one's OPERATOR_REGISTERS, with the note's attenuation taken out


def read_patch(registers: Sequence[int], place: int) -> tuple[Patch, int]:
    """The instrument that a voice's registers hold, and its attenuation."""
    algorithm = registers[ALGORITHM + place] & 7
    feedback = registers[ALGORITHM + place] >> 3 & 7
    vibrato = registers[PANNING + place] & 7
    tremolo = registers[PANNING + place] >> 4 & 3
    carriers = CARRIERS[algorithm]
    attenuation = min(registers[ATTENUATION + OPERATOR_OFFSETS[operator] + place] for operator in carriers)
    operators = []
    for operator, offset in enumerate(OPERATOR_OFFSETS):
        settings = {register: registers[register + offset + place] for register in OPERATOR_REGISTERS}
        if operator in carriers:
            settings[ATTENUATION] -= attenuation
        operators.append(tuple(settings.values()))
    return Patch(algorithm, feedback, vibrato, tremolo, tuple(operators)), attenuation


def patch_writes(patch: Patch, attenuation: int) -> list[tuple[int, int]]:
    """The registers and values that set voice 1 to an instrument."""
    writes = []
    for operator, offset in enumerate(OPERATOR_OFFSETS):
        settings = dict(zip(OPERATOR_REGISTERS, patch.operators[operator]))
        if operator in CARRIERS[patch.algorithm]:
            settings[ATTENUATION] += attenuation
        writes += [(register + offset, value) for register, value in settings.items()]
    writes.append((ALGORITHM, patch.feedback << 3 | patch.algorithm))
    writes.append((PANNING, BOTH_SPEAKERS | patch.tremolo << 4 | patch.vibrato))
    return writes


def read_pitch(registers: Sequence[int], place: int) -> tuple[int, float]:
    """The octave and the pitch in Hz that a voice's registers hold."""
    high = registers[PITCH_HIGH + place]
    octave = high >> 3 & 7
    return octave, _frequency((high & 7) << 8 | registers[PITCH_LOW + place], octave)


def pitch_writes(octave: int, hz: float) -> list[tuple[int, int]]:
    """The registers and values that set voice 1 to a pitch."""
    number = round(hz / _frequency(1, octave))
    return [(PITCH_HIGH, octave << 3 | number >> 8), (PITCH_LOW, number & 0xFF)]


def _frequency(number: int, octave: int) -> float:
    """The pitch in Hz of a chip frequency number."""
    return number * CLOCK / 144 / (1 << (21 - octave))
