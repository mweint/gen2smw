"""Tune instruments the way AddmusicK does, with its rounding.

It multiplies the pitch of a note by the instrument's multiplier, which is in 256ths.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from gen2smw.emulator import SNES_RATE

LOWEST, HIGHEST = 24, 93  # AddmusicK's range, o1 c to o6 a
# From AddmusicK's main.asm
PITCH_TABLE = (0x85F, 0x8DE, 0x965, 0x9F4, 0xA8C, 0xB2C, 0xBD6, 0xC8B, 0xD4A, 0xE14, 0xEEA, 0xFCD)
RECORDED_PITCH = 4096  # the S-DSP pitch that plays a sample at SNES_RATE
HIT_PITCH = 60  # o4 c, used for drums and one-note instruments
MAX_CENTS_OFF = 6  # if a note is further off, write the instrument an octave higher


def dsp_pitch(key: int, multiplier: np.ndarray | int) -> np.ndarray | int:
    """The pitch AddmusicK sends to the S-DSP for a written key, including its rounding."""
    octave, step = divmod(key - LOWEST, 12)
    return (2 * PITCH_TABLE[step] >> 6 - octave) * multiplier >> 8


def tune(rates: dict[int, float], uses: Counter[int], highest: int) -> tuple[int, int]:
    """Find the multiplier that suits the most-played notes best, and how many semitones higher to write the notes.

    `rates` is how fast each pitch has to play the sample, in Hz, and `uses` how often the song plays it.
    `highest` is the highest pitch, bends included. If the rounding is too coarse, the notes are written an octave
    or more higher.
    """
    options = []
    for raised in range(0, max(HIGHEST - highest, 0) + 1, 12):
        cents_off, multiplier = _best_multiplier(rates, uses, raised)
        options.append((cents_off, raised, multiplier))
        if cents_off <= MAX_CENTS_OFF:
            break
    _, raised, multiplier = min(options)
    return multiplier, raised


def tune_one_pitch(rate: float) -> tuple[int, int]:
    """The same for an instrument that is only written as HIT_PITCH and plays the sample at the rate it has."""
    return tune({HIT_PITCH: rate}, Counter([HIT_PITCH]), HIT_PITCH)


def _best_multiplier(rates: dict[int, float], uses: Counter[int], raised: int) -> tuple[float, int]:
    """Find the best multiplier if the notes are written this much higher.

    Returns how many cents the worst note is then off, and the multiplier.
    """
    main_pitch = max(uses, key=lambda pitch: uses[pitch])
    estimate = rates[main_pitch] / SNES_RATE * RECORDED_PITCH * 256 / dsp_pitch(main_pitch + raised, 256)
    multipliers = np.arange(int(estimate * 0.98), int(estimate * 1.02) + 2)
    cents = np.array([1200 * np.log2(dsp_pitch(pitch + raised, multipliers) * SNES_RATE / RECORDED_PITCH / rates[pitch])
                      for pitch in uses])
    best = np.average(cents ** 2, axis=0, weights=list(uses.values())).argmin()
    return float(abs(cents[:, best]).max()), int(multipliers[best])
