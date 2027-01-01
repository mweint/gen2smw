"""Tune instruments the way AddmusicK does, with its rounding.

It multiplies the pitch of a note by the instrument's multiplier, which is in 256ths.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from gen2smw.emulator import SNES_RATE

LOWEST, HIGHEST = 24, 93  # AddmusicK's range, o1 c to o6 a
# From AddmusicK's main.asm
PITCH_TABLE = np.array([0x85F, 0x8DE, 0x965, 0x9F4, 0xA8C, 0xB2C, 0xBD6, 0xC8B, 0xD4A, 0xE14, 0xEEA, 0xFCD, 0x10BE])
HIGHEST_MULTIPLIER = 0xFFFF  # two-byte instrument field
RECORDED_PITCH = 4096  # the S-DSP pitch that plays a sample at SNES_RATE
HIT_PITCH = 60  # o4 c before octave shifts, for the fastest hits of drums


def dsp_pitch(key: int, multiplier: np.ndarray | int, bend: np.ndarray | int = 0) -> np.ndarray | int:
    """The pitch AddmusicK sends to the S-DSP for a written key, including its rounding.

    `bend` is in 256ths of a semitone, and so is the multiplier, as a share of 1.
    """
    semitones, fraction = np.divmod(bend, 256)
    octave, step = np.divmod(key + semitones - LOWEST, 12)
    between = (PITCH_TABLE[step + 1] - PITCH_TABLE[step]) * fraction >> 8
    return (2 * (PITCH_TABLE[step] + between) >> 6 - octave) * multiplier >> 8


@dataclass(frozen=True)
class Tuning:
    multiplier: int
    root: float  # written semitone at the sample's own rate
    hz: float  # or playback speed for drums

    def pitch(self, hz):
        return self.root + 12 * math.log2(hz / self.hz)


def tune(rate, hz, pitches, drum=False):
    """Choose the octave and multiplier together, minimizing the driver's pitch error."""
    root = HIT_PITCH if drum else 69 + 12 * math.log2(hz / 440)
    offsets = Counter(12 * math.log2(p / hz) for p in pitches)
    steps = np.array(list(offsets))
    wanted = rate * RECORDED_PITCH / SNES_RATE * 2 ** (steps / 12)
    choices = []
    # A nearly keyboard-wide part may have no octave transposition that fits.
    # A different root key still uses the same recording and the same intervals.
    roots = range(math.ceil(LOWEST - min(steps)), math.floor(HIGHEST - max(steps)) + 1)
    for written in roots:
        keys = np.rint(written + steps).astype(int)
        fraction = np.rint((written + steps - keys) * 256).astype(int)
        ideal = wanted * 256 / dsp_pitch(keys, 256, fraction)
        multipliers = np.arange(max(1, math.floor(ideal.min())), min(HIGHEST_MULTIPLIER, math.ceil(ideal.max())) + 1)
        if not len(multipliers):
            continue
        heard = dsp_pitch(keys[:, None], multipliers, fraction[:, None])
        error = np.average((1200 * np.log2(heard / wanted[:, None])) ** 2, weights=list(offsets.values()), axis=0)
        best = error.argmin()
        choices.append(((written - round(root)) % 12 != 0, error[best], abs(written - root),
                        written, int(multipliers[best])))
    if not choices:
        raise ValueError("Pitch range outside AddmusicK's keyboard")
    _, _, _, key, multiplier = min(choices)
    return Tuning(multiplier, key, hz)
