"""The SN76489, the Genesis's square-wave chip: its registers, and what they make it play.

It has three voices that play square waves, and one that plays noise. The noise is a row of random bits, or a buzz:
one bit that comes back every 16 bits, which has a pitch. The bits come at one of three speeds, or at the pitch of the
third square wave.
"""

from __future__ import annotations

from collections.abc import Sequence

CLOCK = 3579545  # Hz, NTSC consoles
VOICES = range(6, 10)  # they count on from the FM chip's
THIRD_SQUARE, NOISE_VOICE = VOICES[2:]

# Every voice has two registers
PITCH, VOLUME = 0, 1
REGISTERS = 2 * len(VOICES)
SILENT = 15  # volume, in steps below full
STEP = 2.0  # dB
HIGHEST = 13000  # Hz; games go above this to silence a square wave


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


def standing_level(registers: Sequence[int], voice: int) -> float | None:
    """How high a square wave stands on average if it's too fast to hear, as a share of its volume, or else None.

    With the shortest periods it doesn't move at all.
    """
    period = registers[register_of(voice, PITCH)]
    if CLOCK / 32 / max(period, 1) <= HIGHEST:
        return None
    return 1.0 if period <= 1 else 0.5
