"""Find the S-DSP envelopes that change the volume of a square-wave note like the game does.

The game sets the volume again on every frame, in steps of 2 dB. The S-DSP can let a note come in, let it fall to a
level at one speed, and fade it from there at another.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from itertools import product

import numpy as np

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.volume import GONE
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.sn76489 import STEP, VOLUMES, Shape
from gen2smw.reading.vgm import FRAME, RATE

# Samples per step for each S-DSP rate; at the first one nothing changes
RATE_STEPS = (math.inf, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80,
         64, 48, 40, 32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1)
INSTANT, FASTEST, NO_FALL = 15, 7, 7  # an attack, a decay and a level that you don't hear


def _fall() -> np.ndarray:
    """How high an envelope is after each step down. The lower it is, the smaller the steps."""
    heights = [2047]
    while heights[-1] > 0:
        heights.append(heights[-1] - ((heights[-1] - 1) >> 8) - 1)
    return np.array(heights)


FALL = _fall()
FULL = FALL[0]
ATTACK_STEP = 32  # how much it goes up at once

SILENCE = -60.0  # dB; nothing below this counts
CLOSE = 2.5  # dB that the volume may be off at the peak
CLOSE_IN_QUIET = 0.1  # how much more for each dB below the peak
LEVELING = 2  # dB that a whole note may be turned up or down to get closer
PLAINER = 0.3  # dB that a plainer envelope may be further off than the closest
MOMENTS = 200  # how many moments to compare
SHORTEST_PART = 4 * FRAME
MANY, LAST_ENVELOPES = 8000, 64  # samples to work out at once, and how many envelopes to remember them for


@dataclass(frozen=True)
class Envelope:
    """The numbers that the S-DSP takes. Without any, a note stays as loud as its sample."""

    attack: int = INSTANT
    decay: int = FASTEST
    sustain_level: int = NO_FALL
    sustain_rate: int = 0

    @property
    def registers(self) -> tuple[int, int]:
        return 0x80 | self.decay << 4 | self.attack, self.sustain_level << 5 | self.sustain_rate

    @property
    def plainness(self) -> int:
        """How many of its parts you don't hear."""
        return (self.attack == INSTANT) + (self.sustain_level == NO_FALL) + (self.sustain_rate == 0)

    @property
    def rises_until(self) -> float:
        """In samples, like all times here."""
        return 0.0 if self.attack == INSTANT else FULL / ATTACK_STEP * RATE_STEPS[2 * self.attack + 1]

    @property
    def fades_from(self) -> tuple[float, int]:
        """The time, and the place in FALL."""
        steps = int(np.argmax(FALL < 256 * (self.sustain_level + 1)))
        return self.rises_until + steps * self.decay_rate, steps

    @property
    def decay_rate(self) -> float:
        return RATE_STEPS[2 * self.decay + 16]

    @property
    def gone(self) -> float:
        """Seconds until it's GONE."""
        steps = int(np.argmax(FALL < FULL * 10 ** (-GONE / 20)))
        time, first = self.fades_from
        if steps <= first:
            return (self.rises_until + steps * self.decay_rate) / SNES_RATE
        return (time + (steps - first) * RATE_STEPS[self.sustain_rate]) / SNES_RATE


@dataclass(frozen=True)
class Fit:
    """An envelope that is close to what the game does."""

    envelope: Envelope
    louder: int  # dB to turn the note up


@dataclass(frozen=True)
class Part:
    """A part of a shape that one envelope can follow."""

    start: int
    shape: Shape  # with times and steps counted from its own start and peak
    quieter: int  # steps from the whole shape's peak to this one's


def split(shape: Shape, end: int) -> list[Part]:
    """Split a shape into as few parts as it takes for the S-DSP to follow it. Empty if it can't."""
    if fit(shape, end):
        return [Part(0, shape, 0)]
    for index in reversed(range(1, len(shape))):
        after = shape[index][0]
        first, rest = _part(shape[:index]), _part(shape[index:])
        if min(after, end - after) >= SHORTEST_PART and fit(first.shape, after):
            others = split(rest.shape, end - after)
            if others:
                return [first, *(replace(part, start=after + part.start, quieter=rest.quieter + part.quieter)
                                 for part in others)]
    return []


def shape_after(shape: Shape, start: int) -> Part:
    """What is left of a shape after a while."""
    now = [step for time, step in shape if time <= start][-1]
    return _part(((start, now), *((time, step) for time, step in shape if time > start)))


def _part(shape: Shape) -> Part:
    start, quieter = shape[0][0], min(step for _, step in shape)
    return Part(start, tuple((time - start, step - quieter) for time, step in shape), quieter)


@cache
def fit(shape: Shape, end: int) -> Fit | None:
    """The envelope that is closest to a shape until it ends, or None if none is close.

    What the game does may come a frame early or late.
    """
    times = np.linspace(0, end, MOMENTS, endpoint=False)
    wanted = _levels(shape, times)
    around = [_levels(shape, times + late) for late in np.linspace(-FRAME, FRAME, 5)]
    slack = CLOSE - CLOSE_IN_QUIET * wanted
    lowest, highest = np.min(around, axis=0) - slack, np.max(around, axis=0) + slack
    lowest[times < FRAME] = -np.inf  # a note comes out of silence

    envelopes = _envelopes(has_attack=wanted[0] < wanted.max())
    falls = curves(envelopes, times / RATE)
    loudness = 10 ** (wanted / 20)
    louder = np.round((wanted - falls) @ loudness / loudness.sum()).clip(-LEVELING, LEVELING)
    falls += louder[:, None]
    errors = np.sqrt((falls - wanted) ** 2 @ loudness / loudness.sum())
    errors[((falls < lowest) | (falls > highest)).any(axis=1)] = np.inf
    if np.isinf(errors).all():
        return None
    close = np.flatnonzero(errors <= errors.min() + PLAINER)
    best = max(close, key=lambda index: (envelopes[index].plainness, -errors[index]))
    return Fit(envelopes[best], int(louder[best]))


def average_powers(notes: list[Note], envelope: Envelope) -> tuple[float, float]:
    """The average power while some notes play: in the game, and with an envelope. 1 is that of full volume."""
    lengths = [note.end - note.start for note in notes]
    in_game, with_envelope = [], []
    for note, length in zip(notes, lengths):
        times = np.linspace(0, length, MOMENTS, endpoint=False)
        volumes = np.array(VOLUMES)[note.attenuation + _steps(note.patch.shape, times)]
        in_game.append((volumes ** 2).mean())
        with_envelope.append((10 ** (curves([envelope], times / RATE) / 10)).mean())
    return float(np.average(in_game, weights=lengths)), float(np.average(with_envelope, weights=lengths))


def curves(envelopes: list[Envelope], seconds: np.ndarray) -> np.ndarray:
    """The volume in dB of each envelope (rows) at some times (columns)."""
    samples = seconds * SNES_RATE
    rises_until = np.array([one.rises_until for one in envelopes])[:, None]
    risen = FULL * samples / np.maximum(rises_until, 1)
    height = np.where(samples < rises_until, risen, FALL[_places(_steps_down(envelopes, samples))])
    return _decibels(height)


def shares(envelope: Envelope, count: int) -> np.ndarray:
    """How much an envelope leaves of each of the first samples of a note that is held."""
    return _shares(envelope, math.ceil(count / MANY) * MANY)[:count]


@lru_cache(LAST_ENVELOPES)  # because every instrument is tried with many notes
def _shares(envelope: Envelope, count: int) -> np.ndarray:
    samples = np.arange(count) / SNES_RATE * SNES_RATE
    share = FALL_SHARES[_places(_steps_down([envelope], samples)[0])]
    rising = samples < envelope.rises_until
    if rising.any():
        share[rising] = 10 ** (_decibels(FULL * samples[rising] / envelope.rises_until) / 20)
    share.flags.writeable = False
    return share


def let_go_shares(envelope: Envelope, count: int, let_go: float, release: int) -> np.ndarray:
    """The same if the sustain rate changes to `release` once the note is let go after so many seconds.

    That changes nothing before the envelope's first fall is over.
    """
    changes = max(let_go * SNES_RATE, envelope.fades_from[0])
    after = (np.arange(math.ceil(changes), count) / SNES_RATE * SNES_RATE - changes).clip(0)
    steps = _steps_down([envelope], np.array([changes]))[0] + times_in(after, RATE_STEPS[release])
    return np.append(shares(envelope, min(math.ceil(changes), count)), FALL_SHARES[_places(steps)])


def _steps_down(envelopes: list[Envelope], samples: np.ndarray) -> np.ndarray:
    """How many places in FALL each envelope (rows) has gone down at some samples (columns)."""
    rises_until, decay_rate, fade_rate = (np.array(column)[:, None] for column in zip(*(
        (one.rises_until, one.decay_rate, RATE_STEPS[one.sustain_rate]) for one in envelopes)))
    fades_from, first = (column[:, None] for column in np.array([one.fades_from for one in envelopes]).T)
    decay_steps = np.minimum(times_in((samples - rises_until).clip(0), decay_rate), first)
    return decay_steps + times_in((samples - fades_from).clip(0), fade_rate)


def _places(steps: np.ndarray) -> np.ndarray:
    """The places in FALL after so many steps down."""
    return np.minimum(steps, len(FALL) - 1).astype(int)


def times_in(samples: np.ndarray, size: np.ndarray | float) -> np.ndarray:
    """How many times a whole number of samples goes into others. It's what // gives, but that takes much longer."""
    with np.errstate(invalid="ignore"):  # the size can be infinite
        times = np.floor(samples / size)
        return times - (times * size > samples)  # if it was rounded up


def _decibels(height: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(height / FULL, 10 ** (SILENCE / 20)))


FALL_SHARES = 10 ** (_decibels(FALL) / 20)


def _levels(shape: Shape, times: np.ndarray) -> np.ndarray:
    """The volume in dB below the peak at some times."""
    return -STEP * _steps(shape, times)


def _steps(shape: Shape, times: np.ndarray) -> np.ndarray:
    starts, steps = np.array(shape).T
    return steps[(np.searchsorted(starts, times, "right") - 1).clip(0)]


def _envelopes(has_attack: bool) -> list[Envelope]:
    attacks = range(INSTANT + 1) if has_attack else (INSTANT,)
    falling = product(attacks, range(FASTEST + 1), range(NO_FALL), range(len(RATE_STEPS)))
    only_fading = product(attacks, range(len(RATE_STEPS)))
    return ([Envelope(*numbers) for numbers in falling]
            + [Envelope(attack, sustain_rate=rate) for attack, rate in only_fading])
