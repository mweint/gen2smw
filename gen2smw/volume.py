"""Match each note's power and follow audible movement with AddmusicK volume commands."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .beat import Beat
from .instruments.record import Bank
from .instruments.power import GONE
from .instruments.sample import LEVEL as CHANGE
from .emulator import SNES_RATE
from .lengths import Written
from .reading import ym2612 as ym
from .reading.vgm import RATE
from .reading.ym2612 import Speakers

SAME = 1.5  # dB, indistinguishable note levels
WINDOW = 0.05  # seconds, integrate several periods even at bass pitches
MASTER, VELOCITY = 255, 0xFC  # w and the driver's q7f table entry
CENTER, SIDE = 0x51, 0x7F  # driver's pan table
MAX_FADE = 255  # one byte of $E8
# Median and quietest handmade ports, measured on the first 40 seconds in
# 400 ms blocks within 30 dB of the loudest.
TARGET, QUIETEST = 10 ** (-22.7 / 20), 10 ** (-25.8 / 20)
BLOCK, FIRST_SECONDS, QUIET = round(.4 * SNES_RATE), 40, 10 ** (-30 / 10)


@dataclass(frozen=True)
class Change:
    at: int
    ticks: int  # zero for v, otherwise $E8
    volume: int
    tremolo: tuple[int, int, int] | None = None


def _registers(pan):
    level = (VELOCITY * np.arange(256) >> 8) * MASTER >> 8
    return (level * level >> 8) * pan >> 8


REGISTERS = _registers(CENTER)
STEPS, FIRST, WIDTH = np.unique(REGISTERS, return_index=True, return_counts=True)
# A fade interpolates the input v, never the rounded register. The middle of each
# plateau leaves equal room for a fade approaching from either direction.
CENTERS = FIRST + (WIDTH - 1) // 2
CENTERS[0] = 0


def _tremolo(note, beat, curve):
    """Separate the audible LFO fundamental from the held level and its slow trend."""
    source = note.part.source
    patch = getattr(source, 'patch', None)
    if not (isinstance(patch, ym.Patch) and patch.tremolo and source.lfo & ym.LFO_ON
            and any(op and op[3] & 0x80 for op in patch.operators)):
        return None, curve
    hz = ym.LFO_SPEEDS[source.lfo & 7]
    if hz > ym.VIBRATO_SPEEDS[-1] or len(curve) * beat.at(note.start) * hz < 2:
        return None, curve  # two turns distinguish modulation from a swell
    ticks = np.arange(len(curve))
    speed = round(256 * hz * beat.at(note.start))
    angle = 2 * np.pi * ticks * speed / 256
    basis = np.column_stack([np.ones_like(ticks), ticks, np.cos(angle), np.sin(angle)])
    _, _, x, y = np.linalg.lstsq(basis, 20 * np.log10(np.maximum(curve, 1e-12)), rcond=None)[0]
    swing = 2 * np.hypot(x, y)
    if swing < CHANGE:
        return None, curve
    wait = round((np.arctan2(y, x) / (2 * np.pi) % 1) * 256 / speed)
    depth = min(255, round(256 * (1 - 10 ** (-swing / 40))))
    phase = np.maximum(ticks - wait, 0) * speed / 256 % 1
    strength = (1 - (1 - abs(2 * phase - 1)) * depth / 256) ** 2
    return (wait + 1, speed, depth), curve / strength  # driver starts one tick early


def _measure(note, instrument, beat):
    """Hear at least one window of a short strike, but follow movement only while held."""
    part = note.part
    sounding = beat.seconds(note.start, note.sounds)
    duration = min(sounding, max(WINDOW, part.held))
    count = min(len(part.audio), max(1, round(duration * SNES_RATE)))
    time = np.arange(count) / SNES_RATE
    def path(points):
        at, values = np.array(points).T
        return values[np.searchsorted(at - part.source.start, time * RATE, 'right') - 1]
    speed = path(part.pitches) / instrument.tuning.hz
    positions = (np.cumsum(speed) - speed) * instrument.sample.rate / SNES_RATE
    if instrument.sample.loop is None:
        count = np.searchsorted(positions, len(instrument.sample.wave))
    pan = np.where(path(part.sides)[:count] == Speakers.BOTH, CENTER, SIDE)
    source = part.audio[:count].astype(float) ** 2
    played = (instrument.sample.play(positions[:count]) * pan / CENTER) ** 2
    # The S-DSP combines the 15-bit BRR value, voice register and master register.
    scale = 2 ** 28 / 127
    base = scale * np.sqrt(source.sum() / max(played.sum(), 1e-12))
    ticks = max(1, beat.ticks(note.start, min(part.held, count / SNES_RATE)))
    if count <= round(WINDOW * SNES_RATE):
        return base, np.full(ticks, base)
    indices = np.minimum(np.rint(beat.seconds(note.start, np.arange(ticks) + 0.5) * SNES_RATE).astype(int), count - 1)
    def envelope(power):
        average = uniform_filter1d(power, round(WINDOW * SNES_RATE), mode='constant')[indices]
        return np.maximum(average, 1e-12)
    game, sample = envelope(source), envelope(played)
    audible = (sample > sample.max() * 10 ** (-GONE / 10)) & (game > game.max() * 10 ** (-GONE / 10))
    curve = scale * np.sqrt(game / sample)
    if not audible.any():
        return base, np.full(ticks, base)
    return base, np.interp(np.arange(ticks), np.flatnonzero(audible), curve[audible])


def _groups(values):
    """Assign one level to each 1.5 dB span, weighted by its occurrences."""
    group = []
    for level, note in sorted(values, key=lambda pair: pair[0]):
        if group and level > group[0][0] * 10 ** (SAME / 20):
            yield group
            group = []
        group.append((level, note))
    yield group


def _levels(base, curve):
    """Extend a straight fade in v until no slope stays in the audible corridor."""
    if np.all(abs(20 * np.log10(np.maximum(curve, 1e-12) / max(base, 1e-12))) <= CHANGE):
        yield 0, 0, base
        return
    # v is proportional to the square root of amplitude. Keep each line within 3 dB.
    target = np.sqrt(curve)
    margin = 10 ** (CHANGE / 40)
    start = 0
    yield 0, 0, curve[0]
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
            level = (target[start] + duration * slope) ** 2
            yield (end, 0, level) if duration == 1 else (start, duration, level)
        start = end


def _mix(parts):
    """Put the source recordings back on their original timeline and speakers."""
    def frame(time):
        return round(time * SNES_RATE / RATE)
    origin = min(frame(p.source.start) for p in parts)
    end = max(frame(p.source.start) + len(p.audio) for p in parts)
    mix = np.zeros((end - origin, 2), dtype='f')
    for p in parts:
        start = frame(p.source.start) - origin
        out = mix[start:start + len(p.audio)]
        sides = p.sides
        for i, (time, side) in enumerate(sides):
            a = frame(time) - origin - start
            b = frame(sides[i + 1][0]) - origin - start if i + 1 < len(sides) else len(out)
            if side & Speakers.LEFT:
                out[a:b, 0] += p.audio[a:b]
            if side & Speakers.RIGHT:
                out[a:b, 1] += p.audio[a:b]
    return mix


def _gain(mix, loudest):
    """Reserve room for whole notes down to the quietest port. Full scale is absolute."""
    window = mix[:FIRST_SECONDS * SNES_RATE]
    size = min(BLOCK, len(window))
    power = (window[:len(window) // size * size].reshape(-1, size, 2) ** 2).mean(axis=(1, 2))
    rms = np.sqrt(power[power >= power.max() * QUIET].mean())
    limit = max(rms / TARGET, min(loudest / STEPS[-1], rms / QUIETEST), abs(mix).max())
    return 1 / limit if limit else 1


def _commands(levels, gain, tremolo=None):
    """Round the chosen endpoints to the driver's available volume steps."""
    commands = []
    for at, ticks, level in levels:
        v = int(CENTERS[abs(STEPS - gain * level).argmin()])
        if not commands or v != commands[-1].volume:
            commands.append(Change(at, ticks, v, None if commands else tremolo))
    return tuple(commands)


def volumes(lines: list[list[Written]], bank: Bank, beat: Beat) -> dict[Written, tuple[Change, ...]]:
    measured, groups, tremolos = {}, defaultdict(list), {}
    loudest = 0
    for line in lines:
        for note in line:
            base, curve = _measure(note, bank.instruments[note.instrument], beat)
            loudest = max(loudest, base)
            tremolos[note], measured[note] = _tremolo(note, beat, curve)
            if tremolos[note]:
                base = np.sqrt(np.mean(measured[note] ** 2))
            groups[note.instrument].append((base, note))
    gain = _gain(_mix([n.part for n in measured]), loudest)
    result = {}
    for values in groups.values():
        for group in _groups(values):
            # A single level can serve a whole group when it is within
            # 1.5 dB of each note and 3 dB of every audible moment.
            same, motion = 10 ** (SAME / 20), 10 ** (CHANGE / 20)
            low = max(max(base / same, measured[n].max() / motion) for base, n in group)
            high = min(min(base * same, measured[n].min() * motion) for base, n in group)
            level = np.sqrt(low * high) if low <= high else np.mean([base for base, _ in group])
            for _, note in group:
                result[note] = _commands(_levels(level, measured[note]), gain, tremolos[note])
    return result
