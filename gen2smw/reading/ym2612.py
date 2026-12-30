"""The YM2612, the Genesis's FM sound chip: its registers, and the instruments and pitches they hold.

It has six voices of four operators each. Voices 1 to 3 are on port 0 and voices 4 to 6 on port 1, with the
same registers. Voice 6 can play drum samples instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

CLOCK = 7670453  # Hz, NTSC consoles
SAMPLE_CLOCKS = 144  # how many of those the chip takes for a sample
SPECIAL_VOICE = 2  # voices count from 0; in its special mode, each of its operators has its own pitch
DRUM_VOICE = 5

# Registers for the whole chip, on port 0
LFO = 0x22
LFO_ON = 8  # and its speed in the bits below
TIMER_HIGH, TIMER_LOW = 0x24, 0x25  # how long the first timer takes, as 10 bits; the highest number is the shortest
VOICE_3_MODE = 0x27
KEY = 0x28  # a voice, and a bit for each operator that starts; the others are let go
DAC = 0x2A
DAC_ON = 0x2B

# Registers for each operator: add the operator's offset and the voice's place on its port
OPERATOR_REGISTERS = range(0x30, 0xA0, 0x10)
ATTENUATION = 0x40  # one of the above; in steps of ATTENUATION_STEP below full volume
ATTENUATION_STEP = 0.75  # dB
ATTACK = 0x50  # the same
ATTACK_BITS = 0x1F
INSTANT_ATTACK = 20  # nobody hears that it takes some time
QUICK_ATTACK = 16  # takes about as long as a frame
SLOW_ATTACK = 10  # takes half a second, and half as long with each two more
RELEASE = 0x80  # also one of the above, with the level that it holds
RELEASE_BITS = 0xF
DECAY = 0x60  # also one of the above
TREMOLO_ON = 0x80  # the bit in it that lets the LFO change the operator's volume
REPEATING_ENVELOPE = 0x90  # also one of the above
REPEATS = 8  # the bit that turns it on
OPERATOR_BITS = dict(zip(OPERATOR_REGISTERS, (0x7F, 0x7F, 0xDF, 0x9F, 0x1F, 0xFF, 0x0F)))  # those that the chip reads
OPERATOR_OFFSETS = 0, 8, 4, 12  # operators 1 to 4

# Registers for each voice: add the voice's place on its port
PITCH_REGISTERS = range(0xA0, 0xB0)
PITCH_LOW = 0xA0
PITCH_HIGH = 0xA4  # only counts once the low one is written
OPERATOR_PLACES = 9, 10, 8  # where the pitches of operators 1 to 3 are in special mode; 4 has the voice's own
ALGORITHM = 0xB0  # and feedback
PANNING = 0xB4  # and tremolo and vibrato

# The operators you hear, by algorithm; the rest only modulate them
CARRIERS = {0: (3,), 1: (3,), 2: (3,), 3: (3,), 4: (1, 3), 5: (1, 2, 3), 6: (1, 2, 3), 7: (0, 1, 2, 3)}

# The operators that don't change each other, by algorithm: they can play notes of their own in SPECIAL_MODE
APART = {4: ((0, 1), (2, 3)), 5: ((0, 1), (0, 2), (0, 3)), 6: ((0, 1), (2,), (3,)), 7: ((0,), (1,), (2,), (3,))}

SPECIAL_MODE = 0x40  # the bits in VOICE_3_MODE
TIMED_MODE = 0x80  # the same, and the first timer starts all operators again each time that it's over
BOTH_MODES = SPECIAL_MODE | TIMED_MODE
TIMER_ON = 1  # also a bit in VOICE_3_MODE
TIMER_STEPS = 1024
ALL_ON = 0xF  # the bits of all operators in KEY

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
    # Semitones from the note's pitch up to operators 1 to 3, if they have their own pitches. If a timer makes the
    # note's pitch, operator 4 has its own too.
    apart: tuple[float, ...] = ()

    @property
    def started(self) -> int:
        """The operators that a note starts, as the bits in KEY."""
        return sum(1 << number for number, settings in enumerate(self.operators) if settings)

    @property
    def is_timed(self) -> bool:
        """Whether a timer starts it again and again, so fast that you hear that as its pitch."""
        return len(self.apart) == len(OPERATOR_OFFSETS)

    @property
    def starts_slowly(self) -> bool:
        """Whether none of the operators that you hear is loud right away."""
        heard = [self.operators[number] for number in CARRIERS[self.algorithm] if self.operators[number]]
        return all(settings[OPERATOR_REGISTERS.index(ATTACK)] & ATTACK_BITS < QUICK_ATTACK for settings in heard)

    @property
    def has_slow_attack(self) -> bool:
        """Whether an operator gets loud so slowly that you hear where it goes on from."""
        return any(settings[OPERATOR_REGISTERS.index(ATTACK)] & ATTACK_BITS < INSTANT_ATTACK
                   for settings in self.operators if settings)

    @property
    def crawls(self) -> bool:
        """Whether an operator gets loud so slowly that a note sounds different for more than half a second."""
        attacks = [settings[OPERATOR_REGISTERS.index(ATTACK)] & ATTACK_BITS for settings in self.operators if settings]
        return any(0 < attack < SLOW_ATTACK for attack in attacks)

    @property
    def repeats(self) -> bool:
        """Whether an operator's envelope starts again by itself."""
        return any(settings and settings[-1] for settings in self.operators)

    def has_same_envelopes(self, other: Patch) -> bool:
        """Whether the operators get louder and softer just like another instrument's."""
        first = OPERATOR_REGISTERS.index(ATTACK)
        return [settings[first:] for settings in self.operators] == [settings[first:] for settings in other.operators]

    @property
    def has_tremolo_on(self) -> bool:
        """Whether the LFO changes the volume of any operator, if it does that at all."""
        return any(settings[OPERATOR_REGISTERS.index(DECAY)] & TREMOLO_ON for settings in self.operators if settings)

    @property
    def tone_depends_on_volume(self) -> bool:
        """Whether it doesn't sound the same at every volume, because you hear an operator that modulates itself."""
        return self.feedback > 0 and 0 in CARRIERS[self.algorithm]


def heard_bits(register: int, value: int) -> int:
    """A value for one of an operator's registers without the bits that don't change the sound."""
    kind = register & 0xF0
    heard = value & OPERATOR_BITS[kind]
    return 0 if kind == REPEATING_ENVELOPE and not heard & REPEATS else heard


def with_attack_and_release(settings: tuple[int, ...], attack: tuple[int, ...],
                            release: tuple[int, ...]) -> tuple[int, ...]:
    """An operator's settings with the attack and the release of others. All of them can be empty, as in a Patch."""
    changed = list(settings)
    for register, bits, other in ((ATTACK, ATTACK_BITS, attack), (RELEASE, RELEASE_BITS, release)):
        place = OPERATOR_REGISTERS.index(register)
        if settings and other:
            changed[place] = settings[place] & ~bits | other[place] & bits
    return tuple(changed)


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


def semitones_apart(operators: Sequence[Pitch], pitch: Pitch) -> tuple[float, ...]:
    """How far some operators are above a pitch, in tenths: the chip can't play the same distance at every pitch."""
    return tuple(round(12 * (math.log2(hz) - math.log2(pitch[1])), 1) for _, hz in operators)


def is_cut_off(registers: Sequence[int], place: int, operator: int, patch: Patch) -> bool:
    """Whether an operator of a voice is silent, or fades at once though it didn't when the voice had this patch."""
    settings, offset = patch.operators[operator], OPERATOR_OFFSETS[operator] + place
    if not settings or registers[ATTENUATION + offset] >= SILENT_ATTENUATION:
        return True
    release = settings[OPERATOR_REGISTERS.index(RELEASE)] & RELEASE_BITS
    return release < RELEASE_BITS == registers[RELEASE + offset] & RELEASE_BITS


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


def read_timer(registers: Sequence[int]) -> float:
    """How often the first timer is over, in Hz."""
    number = registers[TIMER_HIGH] << 2 | registers[TIMER_LOW] & 3
    return CLOCK / SAMPLE_CLOCKS / (TIMER_STEPS - number)


def timer_writes(hz: float) -> list[tuple[int, int]]:
    """The registers and values that set the first timer to a pitch."""
    number = TIMER_STEPS - max(round(CLOCK / SAMPLE_CLOCKS / hz), 1)
    return [(TIMER_HIGH, number >> 2), (TIMER_LOW, number & 3)]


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
