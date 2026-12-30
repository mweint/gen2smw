"""The SN76489, the Genesis's square-wave chip: its registers, and what they make it play.

It has three voices that play square waves, and one that plays noise. The noise is a row of random bits, or a buzz:
one bit that comes back every 16 bits, which has a pitch. The bits come at one of three speeds, or at the pitch of the
third square wave.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

CLOCK = 3579545  # Hz, NTSC consoles
VOICES = range(6, 10)  # they count on from the FM chip's
THIRD_SQUARE, NOISE_VOICE = VOICES[2:]

# Every voice has two registers
PITCH, VOLUME = 0, 1
REGISTERS = 2 * len(VOICES)
SILENT = 15  # volume, in steps below full
STEP = 2.0  # dB
# How loud the emulator plays each volume. It rounds them, so that quiet ones are up to 8 dB below the chip's.
VOLUMES = tuple(value / 64 for value in (64, 50, 39, 31, 24, 19, 15, 12, 9, 7, 5, 4, 3, 2, 1, 0))

# What the noise's PITCH holds
RANDOM = 4  # the bit for random noise
SPEED = 3  # the bits for its speed
FOLLOW = 3  # the speed for the pitch of the third square wave
PERIODS = 16, 32, 64  # of the square waves that are as fast as the other speeds
NOISE_BITS = 16  # how many bits it takes for a buzz to come back

NEAR = 0.01  # share; a PAL console's chip is this much slower
HIGHEST = 13000  # Hz; games go above this to silence a square wave


class Waveform(Enum):
    SQUARE = "square"
    BUZZ = "buzz"
    NOISE = "noise"


Shape = tuple[tuple[int, int], ...]  # (time after the start, steps below the loudest) for each change of volume


@dataclass(frozen=True)
class SquarePatch:
    """A square-wave instrument: what it plays, and how the game changes the volume while it does."""

    waveform: Waveform
    shape: Shape


def register_of(voice: int, kind: int) -> int:
    """The number of a voice's PITCH or VOLUME."""
    return 2 * (voice - VOICES.start) + kind


def voice_and_kind(register: int) -> tuple[int, int]:
    """The other way around."""
    return VOICES.start + register // 2, register % 2


def is_square_pitch(register: int) -> bool:
    """Whether it's the pitch of a square wave. That has 10 bits, all others have 4 or fewer."""
    return register % 2 == PITCH and register != register_of(NOISE_VOICE, PITCH)


def written_bytes(register: int, value: int) -> tuple[int, ...]:
    """The bytes that set a register."""
    first = 0x80 | register << 4 | value & 15
    return (first, value >> 4) if is_square_pitch(register) else (first,)


def noise_follows(registers: Sequence[int]) -> bool:
    """Whether the noise is as fast as the third square wave."""
    return registers[register_of(NOISE_VOICE, PITCH)] & SPEED == FOLLOW


def read_sound(registers: Sequence[int], voice: int) -> tuple[Waveform, float]:
    """What a voice plays, and its pitch in Hz. Random noise has the pitch of a buzz with the same speed."""
    value = registers[register_of(voice, PITCH)]
    if voice != NOISE_VOICE:
        return Waveform.SQUARE, _frequency(Waveform.SQUARE, value)
    follows = noise_follows(registers)
    period = registers[register_of(THIRD_SQUARE, PITCH)] if follows else PERIODS[value & SPEED]
    waveform = Waveform.NOISE if value & RANDOM else Waveform.BUZZ
    return waveform, _frequency(waveform, period)


def standing_level(registers: Sequence[int], voice: int) -> float | None:
    """How high a square wave stands on average if it's too fast to hear, as a share of its volume, or else None.

    With the shortest periods it doesn't move at all.
    """
    period = registers[register_of(voice, PITCH)]
    if _frequency(Waveform.SQUARE, period) <= HIGHEST:
        return None
    return 1.0 if period <= 1 else 0.5


def is_melodic(waveform: Waveform, hz: float) -> bool:
    """Whether a sound has a pitch that the composer chose. A buzz at one of the chip's own speeds is more of a drum."""
    is_own_speed = any(abs(hz / _frequency(waveform, period) - 1) < NEAR for period in PERIODS)
    return waveform == Waveform.SQUARE or waveform == Waveform.BUZZ and not is_own_speed


def sound_writes(waveform: Waveform, hz: float) -> list[tuple[int, int]]:
    """The registers and values that play a sound at full volume."""
    period = round(_frequency(waveform, 1) / hz)
    if waveform == Waveform.SQUARE:
        voice = VOICES.start
        return [(register_of(voice, PITCH), period), (register_of(voice, VOLUME), 0)]
    kind = FOLLOW | (RANDOM if waveform == Waveform.NOISE else 0)
    return [(register_of(THIRD_SQUARE, PITCH), period), (register_of(NOISE_VOICE, PITCH), kind),
            (register_of(NOISE_VOICE, VOLUME), 0)]


def _frequency(waveform: Waveform, period: int) -> float:
    """The pitch in Hz of a square wave with this period, or of noise that is as fast."""
    return CLOCK / 32 / max(period, 1) / (1 if waveform == Waveform.SQUARE else NOISE_BITS)
