"""The YM2612, the Genesis's FM sound chip: its registers, and the instruments and pitches they hold.

It has six voices of four operators each. Voices 1 to 3 are on port 0 and voices 4 to 6 on port 1, with the
same registers. Voice 6 can play drum samples instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import IntEnum

CLOCK = 7670453  # Hz, NTSC consoles
SAMPLE_CLOCKS = 144  # how many of those the chip takes for a sample
DRUM_VOICE = 5

# Registers for the whole chip, on port 0
LFO = 0x22
LFO_ON = 8  # and its speed in the bits below
KEY = 0x28  # a voice, and a bit for each operator that starts; the others are let go
DAC = 0x2A
DAC_ON = 0x2B

# Registers for each operator: add the operator's offset and the voice's place on its port
OPERATOR_REGISTERS = range(0x30, 0xA0, 0x10)
ATTENUATION = 0x40  # one of the above; in steps of ATTENUATION_STEP below full volume
ATTENUATION_STEP = 0.75  # dB
DECAY, LATER_DECAY = 0x60, 0x70  # also two of the above; the first with the bit for tremolo
RELEASE = 0x80  # and the level where the first decay ends, in the upper half
REPEATING_ENVELOPE = 0x90
REPEATS = 8  # the bit that turns it on
HOLDS = 1  # the bit that stops it after the first time
OPERATOR_BITS = dict(zip(OPERATOR_REGISTERS, (0x7F, 0x7F, 0xDF, 0x9F, 0x1F, 0xFF, 0x0F)))  # those that the chip reads
OPERATOR_OFFSETS = 0, 8, 4, 12  # operators 1 to 4

# Registers for each voice: add the voice's place on its port
PITCH_LOW = 0xA0
PITCH_HIGH = 0xA4  # only counts once the low one is written
ALGORITHM = 0xB0  # and feedback
PANNING = 0xB4  # and tremolo and vibrato

# The operators you hear, by algorithm; the rest only modulate them
CARRIERS = {0: (3,), 1: (3,), 2: (3,), 3: (3,), 4: (1, 3), 5: (1, 2, 3), 6: (1, 2, 3), 7: (0, 1, 2, 3)}

SILENT_ATTENUATION = 127  # the lowest volume

# Hz. It takes 128 steps, each as long as so many samples. Tables with 3.98 Hz and up are for a faster clock.
LFO_SPEEDS = tuple(CLOCK / SAMPLE_CLOCKS / 128 / samples for samples in (108, 77, 71, 67, 62, 44, 8, 5))
VIBRATO_SPEEDS = LFO_SPEEDS[:6]  # the others are too fast to hear as vibrato
VIBRATO_DEPTHS = 0, 3.4, 6.7, 10, 14, 20, 40, 80  # cents


class Speakers(IntEnum):
    """Where a voice is heard, as the bits in PANNING. A voice in one speaker is as loud there as one in both."""

    NONE = 0
    RIGHT = 0x40
    LEFT = 0x80
    BOTH = 0xC0


Pitch = tuple[int, float]  # octave setting and Hz; the same pitch sounds different in another octave


@dataclass(frozen=True)
class Patch:
    """An FM instrument."""

    algorithm: int
    feedback: int
    vibrato: int
    tremolo: int
    # Each one's OPERATOR_REGISTERS, with the note's attenuation taken out. Empty for one that the note doesn't start.
    operators: tuple[tuple[int, ...], ...]

    @property
    def started(self) -> int:
        """The operators that a note starts, as the bits in KEY."""
        return sum(1 << number for number, settings in enumerate(self.operators) if settings)

    @property
    def pulses(self) -> bool:
        """Whether the chip strikes this sound again by itself: the envelopes that it repeats all run at one speed."""
        return len({(op[2], op[3] & 31, *op[4:]) for op in self.operators if op and op[-1] & (REPEATS | HOLDS) == REPEATS}) == 1

    @property
    def held(self) -> Patch:
        """This instrument without the envelopes that the chip repeats in the operators that you hear."""
        operators = list(self.operators)
        for number in CARRIERS[self.algorithm]:
            settings = dict(zip(OPERATOR_REGISTERS, operators[number]))
            if settings and settings[REPEATING_ENVELOPE] & (REPEATS | HOLDS) == REPEATS:
                # It gets to full volume, and stays there until it's let go.
                settings |= {DECAY: 0, LATER_DECAY: 0, RELEASE: settings[RELEASE] & 0x0F, REPEATING_ENVELOPE: 0}
                operators[number] = tuple(settings.values())
        return replace(self, operators=tuple(operators))

    def wobbles(self, lfo: int) -> tuple[bool, bool]:
        """Whether the chip's tremolo moves the sound's volume, and whether it moves its tone."""
        moved = {number for number, settings in enumerate(self.operators) if settings and settings[3] & 0x80}
        if not (lfo & LFO_ON and self.tremolo):
            moved = set()
        carriers = set(CARRIERS[self.algorithm])
        return bool(moved & carriers), bool(moved - carriers)


def heard_bits(register: int, value: int) -> int:
    """A value for one of an operator's registers without the bits that don't change the sound."""
    kind = register & 0xF0
    heard = value & OPERATOR_BITS[kind]
    return 0 if kind == REPEATING_ENVELOPE and not heard & REPEATS else heard


def read_patch(registers: Sequence[int], place: int, started: int) -> tuple[Patch, int]:
    """The instrument that a voice's registers hold for a note that starts these operators, and its attenuation."""
    algorithm = registers[ALGORITHM + place] & 7
    feedback = registers[ALGORITHM + place] >> 3 & 7
    vibrato = registers[PANNING + place] & 7
    tremolo = registers[PANNING + place] >> 4 & 3
    carriers = [operator for operator in CARRIERS[algorithm] if started >> operator & 1]
    attenuation = min((registers[ATTENUATION + OPERATOR_OFFSETS[operator] + place] for operator in carriers),
                      default=SILENT_ATTENUATION)
    operators = []
    for operator, offset in enumerate(OPERATOR_OFFSETS):
        if not started >> operator & 1:
            operators.append(())
            continue
        settings = {register: registers[register + offset + place] for register in OPERATOR_REGISTERS}
        if operator in carriers:
            settings[ATTENUATION] -= attenuation
        operators.append(tuple(settings.values()))
    return Patch(algorithm, feedback, vibrato, tremolo, tuple(operators)), attenuation


def patch_writes(patch: Patch, attenuation: int, place: int) -> list[tuple[int, int]]:
    """The registers and values that set a voice to an instrument."""
    writes = []
    for operator, offset in enumerate(OPERATOR_OFFSETS):
        settings = dict(zip(OPERATOR_REGISTERS, patch.operators[operator]))
        if settings and operator in CARRIERS[patch.algorithm]:
            settings[ATTENUATION] = min(settings[ATTENUATION] + attenuation, SILENT_ATTENUATION)
        writes += [(register + offset + place, value) for register, value in settings.items()]
    writes.append((ALGORITHM + place, patch.feedback << 3 | patch.algorithm))
    writes.append((PANNING + place, Speakers.BOTH | patch.tremolo << 4 | patch.vibrato))
    return writes


def read_speakers(panning: int) -> Speakers:
    """The speakers that a value of PANNING holds."""
    return Speakers(panning & Speakers.BOTH)


def read_pitch(registers: Sequence[int], place: int) -> Pitch:
    """The pitch that the registers at a place hold."""
    high = registers[PITCH_HIGH + place]
    octave = high >> 3 & 7
    return octave, _frequency((high & 7) << 8 | registers[PITCH_LOW + place], octave)


def pitch_writes(octave: int, hz: float, place: int) -> list[tuple[int, int]]:
    """The registers and values that set a place to a pitch."""
    number = round(hz / _frequency(1, octave))
    return [(PITCH_HIGH + place, octave << 3 | number >> 8), (PITCH_LOW + place, number & 0xFF)]


def _frequency(number: int, octave: int) -> float:
    """The pitch in Hz of a chip frequency number. An operator with 0 stands still, which is as good as the lowest."""
    return max(number, 1) * CLOCK / SAMPLE_CLOCKS / (1 << (21 - octave))
