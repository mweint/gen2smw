"""Read the drum samples that a game plays on the square-wave chip.

A square wave that is too high to hear stands still at its volume. So a game can play a sample by changing the volume
all the time. Each voice only has 16 volumes, so some games use several voices for one sample, which add up.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from gen2smw.reading import sn76489
from gen2smw.reading.sn76489 import SILENT, STEP, VOICES, VOLUME
from gen2smw.reading.vgm import SQUARE, UNHEARD, Log, Run
from gen2smw.reading.written import STILL, find_hits, leaves_out_repeats

SAMPLE_CHANGES = 8  # if there are more changes of volume than this within UNHEARD, it's a drum sample
SINGLES = 0.1  # at least this share of the writes come one sample after the last, even if a file leaves some out
SILENCE, FURTHEST = 128, 127  # how samples count: the middle, and how far they can be from it


@dataclass(frozen=True)
class SquareSamples:
    """The hits, and the voices that play them together."""

    hits: list[Run] = field(default_factory=list)
    voices: tuple[int, ...] = ()


def first_sample(times: Sequence[int]) -> int | None:
    """When a voice's volume starts to change so often that it's a sample, if it does."""
    return next((first for first, last in zip(times, times[SAMPLE_CHANGES:]) if last - first < UNHEARD), None)


def read_samples(log: Log) -> SquareSamples:
    """The hits, with samples that are FURTHEST from SILENCE if all voices go from silent to loud."""
    writes = _writes(log)
    voices = tuple(voice for voice, own in writes.items() if first_sample([time for time, _ in own]) is not None)
    if not voices:
        return SquareSamples()
    times, levels = _together([writes[voice] for voice in voices])
    lasts = np.diff(times, append=times[-1])
    middle = np.average(levels, weights=lasts * (lasts < STILL))
    values = np.round(SILENCE + FURTHEST * (levels - middle) / len(voices)).astype(int)
    has_gaps = all(leaves_out_repeats([level for _, level in writes[voice]]) for voice in voices)
    return SquareSamples(find_hits(times, values, has_gaps), voices)


def _writes(log: Log) -> dict[int, list[tuple[int, float]]]:
    """When the game sets each square wave's volume while it's too high to hear, and how high it then stands."""
    registers = [0] * sn76489.REGISTERS
    writes: dict[int, list[tuple[int, float]]] = {voice: [] for voice in VOICES if voice != sn76489.NOISE_VOICE}
    for voice in writes:
        registers[sn76489.register_of(voice, VOLUME)] = SILENT
    for time, port, register, value in log.commands:
        if port != SQUARE:
            continue
        registers[register] = value
        voice, kind = sn76489.voice_and_kind(register)
        if voice in writes:
            share, volume = sn76489.standing_level(registers, voice), registers[sn76489.register_of(voice, VOLUME)]
            level = share * 10 ** (-STEP * volume / 20) if share and volume != SILENT else 0.0
            before = writes[voice][-1][1] if writes[voice] else 0.0
            if level != before or share and kind == VOLUME:
                writes[voice].append((time, level))
    return writes


def _together(voices: list[list[tuple[int, float]]]) -> tuple[np.ndarray, np.ndarray]:
    """When the sum of some voices changes, and that. The game takes a moment to write to all of them."""
    steps = [np.diff([time for time, _ in writes]) for writes in voices]
    moment = min(float(np.quantile(own[own > 0], SINGLES)) for own in steps) / 2
    levels = [0.0] * len(voices)
    times: list[int] = []
    sums: list[float] = []
    for time, voice, level in sorted((time, voice, level) for voice, writes in enumerate(voices)
                                     for time, level in writes):
        levels[voice] = level
        if not times or time - times[-1] >= moment:
            times.append(time)
            sums.append(0.0)
        sums[-1] = sum(levels)
    return np.array(times), np.array(sums)
