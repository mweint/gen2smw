"""Tune instruments the way AddmusicK does, with its rounding.

It multiplies the pitch of a note by the instrument's multiplier, which is in 256ths.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from gen2smw.emulator import SNES_RATE
from gen2smw.reading.fm_notes import Pitches

LOWEST, HIGHEST = 24, 93  # AddmusicK's range, o1 c to o6 a
REACH = HIGHEST - LOWEST - 2  # semitones between the lowest and the highest pitch of an instrument, before rounding
WIDEST = HIGHEST - LOWEST - 11  # semitones that it always has for an instrument, in one octave or another
# From AddmusicK's main.asm
PITCH_TABLE = np.array([0x85F, 0x8DE, 0x965, 0x9F4, 0xA8C, 0xB2C, 0xBD6, 0xC8B, 0xD4A, 0xE14, 0xEEA, 0xFCD, 0x10BE])
HIGHEST_MULTIPLIER, HIGHEST_DSP_PITCH = 0xFFFF, 0x3FFF
RECORDED_PITCH = 4096  # the S-DSP pitch that plays a sample at SNES_RATE
HIT_PITCH = 60  # o4 c, used for one-note instruments and the fastest hits of drums
PITCH_TOLERANCE = 0.07  # semitones a note may be off
MAX_CENTS_OFF = 5  # if a note is further off, write the instrument an octave higher
WEAKEST, STRONGEST = 0.7, 1.3  # how much of a vibrato has to be left after the rounding, and how much it may grow
TURNS = np.arange(0, 1, 0.02)  # moments in the first turn of a vibrato


def dsp_pitch(key: int, multiplier: np.ndarray | int, bend: np.ndarray | int = 0) -> np.ndarray | int:
    """The pitch AddmusicK sends to the S-DSP for a written key, including its rounding.

    `bend` is in 256ths of a semitone, and so is the multiplier, as a share of 1.
    """
    semitones, fraction = np.divmod(bend, 256)
    octave, step = np.divmod(key + semitones - LOWEST, 12)
    between = (PITCH_TABLE[step + 1] - PITCH_TABLE[step]) * fraction >> 8
    return (2 * (PITCH_TABLE[step] + between) >> 6 - octave) * multiplier >> 8


def vibrato_strength(key: int, multiplier: int, cents: float, early: float = 0.0, speedup: float = 1.0) -> float:
    """How closely AddmusicK's vibrato follows the one it should play: 1 is right, 0 is none.

    It can start `early`, in turns, and turn faster.
    """
    phase = np.floor((TURNS * speedup + early) * 256).astype(int) % 256
    share = 255 - abs(phase % 128 * 4 - 255)  # goes up and down twice; the second time counts as below the note
    bend = np.where(phase < 128, 1, -1) * (share * round(2.56 * cents) >> 8)
    heard = 1200 * np.log2(dsp_pitch(key, multiplier, bend) / dsp_pitch(key, multiplier))
    wanted = cents * (1 - abs((TURNS + 0.25) % 1 * 4 - 2))
    return float(heard @ wanted / (wanted @ wanted))


def tune(rates: dict[int, float], uses: Counter[int], highest: int, vibrato: float = 0.0,
         lowest: float = math.inf, bends: dict[float, float] | None = None) -> tuple[int, int]:
    """Find the multiplier that suits the most-played notes best, and how many semitones higher to write the notes.

    `rates` is how fast each pitch has to play the sample, in Hz, and `uses` how often the song plays it. `bends` is
    like `rates`, for the pitches between semitones that notes start at or bend to. `highest` and `lowest` are the
    furthest that bends go, and `vibrato` is in cents. If the rounding is too coarse, the notes are written an octave or
    more higher, or else lower. Notes that AddmusicK doesn't have are always written higher or lower.
    """
    options = []
    for raised in _possible_raises(min(lowest, *uses), highest):
        cents_off, multiplier = _best_multiplier(rates, uses, raised)
        cents_off = max(cents_off, _bends_off(bends or {}, raised, multiplier))
        strengths = [vibrato_strength(pitch + raised, multiplier, vibrato) for pitch in uses] if vibrato else []
        spoils_vibrato = any(not WEAKEST <= strength <= STRONGEST for strength in strengths)
        options.append((spoils_vibrato, cents_off, raised, multiplier))
        if cents_off <= MAX_CENTS_OFF and not spoils_vibrato:
            break
    *_, raised, multiplier = min(options)
    return multiplier, raised


def tune_one_pitch(rate: float, vibrato: float) -> tuple[int, int]:
    """The same for an instrument that is only written as HIT_PITCH and plays the sample at the rate it has."""
    return tune({HIT_PITCH: rate}, Counter([HIT_PITCH]), HIT_PITCH, vibrato)


def hit_pitch(speed: float) -> float:
    """The pitch of a drum hit, by its speed compared to the drum's fastest hits."""
    return HIT_PITCH + 12 * math.log2(speed)


def far_slides(pitches: Pitches) -> list[int]:
    """When a note slides further away from where it has been than AddmusicK can go."""
    times: list[int] = []
    low, high = math.inf, 0.0
    for time, hz in pitches:
        low, high = min(low, hz), max(high, hz)
        if high > low * 2 ** (REACH / 12):
            times.append(time)
            low = high = hz
    return times


def range_starts(pitches: set[int], spread: int) -> list[int]:
    """Split pitches into ranges of about `spread` semitones, and say where each starts."""
    lowest, count = min(pitches), max(pitches) - min(pitches) + 1
    ranges = math.ceil(count / spread) if count > spread + 1 else 1
    return [lowest + count * i // ranges for i in range(ranges)]


def _possible_raises(lowest: int, highest: int) -> list[int]:
    """How many semitones higher notes from `lowest` to `highest` can be written: the fewest, then more, then less.

    These are octaves, unless the notes are so far apart that they only fit in between.
    """
    if highest - lowest > HIGHEST - LOWEST:
        raise ValueError("an instrument plays notes further apart than AddmusicK can, which isn't supported")
    too_high, too_low = max(highest - HIGHEST, 0), max(LOWEST - lowest, 0)
    nearest = 12 * (math.ceil(too_low / 12) - math.ceil(too_high / 12))
    if not LOWEST - lowest <= nearest <= HIGHEST - highest:
        nearest = HIGHEST - highest
    return [*range(nearest, HIGHEST - highest + 1, 12), *range(nearest - 12, LOWEST - lowest - 1, -12)]


def _bends_off(bends: dict[float, float], raised: int, multiplier: int) -> float:
    """How many cents the worst of these bends is off, because low notes can only bend in big steps."""
    heard = [(dsp_pitch(math.floor(pitch) + raised, multiplier, round(pitch % 1 * 256)), rate)
             for pitch, rate in bends.items()]
    return max((abs(1200 * math.log2(dsp * SNES_RATE / RECORDED_PITCH / rate)) for dsp, rate in heard), default=0.0)


def _best_multiplier(rates: dict[int, float], uses: Counter[int], raised: int) -> tuple[float, int]:
    """Find the best multiplier if the notes are written this much higher.

    Returns how many cents the worst note is then off, and the multiplier.
    """
    main_pitch = max(uses, key=lambda pitch: uses[pitch])
    estimate = rates[main_pitch] / SNES_RATE * RECORDED_PITCH * 256 / dsp_pitch(main_pitch + raised, 256)
    multipliers = np.arange(int(estimate * 0.98), int(estimate * 1.02) + 2, dtype=np.int64)
    cents = np.array([1200 * np.log2(dsp_pitch(pitch + raised, multipliers) * SNES_RATE / RECORDED_PITCH / rates[pitch])
                      for pitch in uses])
    best = np.average(cents ** 2, axis=0, weights=list(uses.values())).argmin()
    return float(abs(cents[:, best]).max()), int(multipliers[best])
