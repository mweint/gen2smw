"""Match each note's power and follow audible movement with AddmusicK volume commands."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .beat import Beat
from .instruments.record import Bank
from .instruments.power import GONE
from .emulator import SNES_RATE
from .lengths import Written
from .reading.vgm import RATE
from .reading.ym2612 import Speakers

SAME, CHANGE = 1.5, 3  # dB, indistinguishable note levels and audible movement
WINDOW = 0.05  # seconds, integrate several periods even at bass pitches
MASTER, VELOCITY = 255, 0xFC  # w and the driver's q7f table entry
CENTER, SIDE = 0x51, 0x7F  # driver's pan table
MAX_FADE = 255  # one byte of $E8


@dataclass(frozen=True)
class Change:
    at: int
    ticks: int  # zero for v, otherwise $E8
    volume: int


def _registers(pan):
    level = (VELOCITY * np.arange(256) >> 8) * MASTER >> 8
    return (level * level >> 8) * pan >> 8


REGISTERS = _registers(CENTER)
STEPS, FIRST, WIDTH = np.unique(REGISTERS, return_index=True, return_counts=True)
# A fade interpolates the input v, never the rounded register. The middle of each
# plateau leaves equal room for a fade approaching from either direction.
CENTERS = FIRST + (WIDTH - 1) // 2
CENTERS[0] = 0


def _measure(note, instrument, beat):
    """Power ratio over the written duration and its moving equivalent at each tick."""
    part = note.part
    count = min(len(part.audio), round(note.ticks * beat.tick * SNES_RATE))
    time = np.arange(count) / SNES_RATE
    def path(points):
        at, values = np.array(points).T
        return values[np.searchsorted(at - part.source.start, time * RATE, 'right') - 1]
    speed = path(part.pitches) / instrument.tuning.hz
    positions = (np.cumsum(speed) - speed) * instrument.sample.rate / SNES_RATE
    pan = np.where(path(part.sides) == Speakers.BOTH, CENTER, SIDE)
    source = part.audio[:count].astype(float) ** 2
    played = (instrument.sample.play(positions) * pan / CENTER) ** 2
    # The S-DSP combines the 15-bit BRR value, voice register and master register.
    scale = 2 ** 28 / 127
    base = scale * np.sqrt(source.sum() / max(played.sum(), 1e-12))
    indices = np.minimum(np.rint((np.arange(note.ticks) + 0.5) * beat.tick * SNES_RATE).astype(int), count - 1)
    def envelope(power):
        average = uniform_filter1d(power, min(count, round(WINDOW * SNES_RATE)), mode='constant')[indices]
        return np.maximum(average, 1e-12)
    game, sample = envelope(source), envelope(played)
    audible = sample > sample.max() * 10 ** (-GONE / 10)
    curve = scale * np.sqrt(game / sample)
    return base, np.interp(np.arange(note.ticks), np.flatnonzero(audible), curve[audible])


def _groups(values):
    """Assign one level to each 1.5 dB span, weighted by its occurrences."""
    group = []
    for level, note in sorted(values, key=lambda pair: pair[0]):
        if group and level > group[0][0] * 10 ** (SAME / 20):
            yield group
            group = []
        group.append((level, note))
    yield group


def _commands(base, curve, gain):
    """Extend a straight fade in v until no slope stays in the audible corridor."""
    def v(value):
        return int(CENTERS[abs(STEPS - gain * value).argmin()])
    if np.all(abs(20 * np.log10(np.maximum(curve, 1e-12) / max(base, 1e-12))) < CHANGE):
        return (Change(0, 0, v(base)),)
    # v is proportional to the square root of amplitude. Allow half the audible change each way.
    target = np.sqrt(curve)
    margin = 10 ** (SAME / 40)
    start = 0
    commands = [Change(0, 0, v(curve[0]))]
    while start < len(target) - 1:
        low, high = -np.inf, np.inf
        for end in range(start + 1, min(len(target), start + MAX_FADE + 1)):
            lower = (target[end] / margin - target[start]) / (end - start)
            upper = (target[end] * margin - target[start]) / (end - start)
            if max(low, lower) > min(high, upper):
                end -= 1
                break
            low, high = max(low, lower), min(high, upper)
        if not low <= 0 <= high:
            duration = end - start
            slope = np.clip((target[end] - target[start]) / duration, low, high)
            volume = v((target[start] + duration * slope) ** 2)
            if volume != commands[-1].volume:
                commands.append(Change(end, 0, volume) if duration == 1 else Change(start, duration, volume))
        start = end
    return tuple(commands)


def volumes(lines: list[list[Written]], bank: Bank, beat: Beat) -> dict[Written, tuple[Change, ...]]:
    measured, groups = {}, defaultdict(list)
    for line in lines:
        for note in line:
            base, curve = _measure(note, bank.instruments[note.instrument], beat)
            measured[note] = curve
            groups[note.instrument].append((base, note))
    # The loudest moment sets the common gain, preserving the balance of all voices.
    gain = REGISTERS[-1] / max(max(c) for c in measured.values())
    result = {}
    for values in groups.values():
        for group in _groups(values):
            level = np.mean([value for value, _ in group])
            for _, note in group:
                result[note] = _commands(level, measured[note], gain)
    return result
