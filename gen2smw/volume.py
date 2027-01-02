"""Match each note's power and follow audible movement with AddmusicK volume commands."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .bars import alike, places
from .beat import Beat
from .instruments.record import SILENT, WINDOW, Bank
from .instruments.power import GONE
from .instruments.sample import LEVEL as CHANGE
from .emulator import SNES_RATE
from .lengths import Written
from .reading import ym2612 as ym
from .reading.vgm import RATE
from .reading.ym2612 import Speakers

SAME = 1.5  # dB, indistinguishable note levels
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
LOUDNESS = 20 * np.log10(np.maximum(REGISTERS, 1e-12))
STEPS, FIRST, WIDTH = np.unique(REGISTERS, return_index=True, return_counts=True)
# A fade interpolates the input v, never the rounded register. The middle of each
# plateau leaves equal room for a fade approaching from either direction.
CENTERS = FIRST + (WIDTH - 1) // 2
CENTERS[0] = 0


def _tremolo(note, beat, curve):
    """Separate the audible LFO fundamental from the held level and its slow trend."""
    source = note.part.source
    patch = getattr(source, 'patch', None)
    if not (isinstance(patch, ym.Patch) and patch.wobbles(source.lfo)[0]):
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


def _measure(note, instrument, beat, mix):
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
    # What's GONE under the note's own peak is still heard where the rest of the song doesn't cover it.
    start = round(part.start * SNES_RATE / RATE)
    song = np.zeros(count)
    there = (mix[start:start + count] ** 2).mean(1)
    song[:len(there)] = there
    covered = game < np.maximum(game.max() * 10 ** (-SILENT / 10), envelope(song) * 10 ** (-GONE / 10))
    audible = (sample > sample.max() * 10 ** (-GONE / 10)) & ((game > game.max() * 10 ** (-GONE / 10)) | ~covered)
    curve = scale * np.sqrt(game / sample)
    if not audible.any():
        return base, np.full(ticks, base)
    return base, np.interp(np.arange(ticks), np.flatnonzero(audible), curve[audible])


def _steps(levels):
    """The register step that's nearest to each level."""
    db = 20 * np.log10(np.maximum(STEPS, 1e-12))
    return abs(db - 20 * np.log10(np.maximum(np.atleast_1d(levels), 1e-12))[:, None]).argmin(axis=1)


def _bounds(curve, off):
    """The lowest and highest volumes that are this many dB off.

    Quiet registers are further apart than what is heard. Then the nearest to either edge will do.
    """
    lowest, highest = _steps(curve / 10 ** (off / 20)), _steps(curve * 10 ** (off / 20))
    return FIRST[lowest], FIRST[highest] + WIDTH[highest] - 1


def _levels(base, curve, gain):
    """Keep one volume if nobody hears the difference. Otherwise follow the wanted one with straight fades."""
    curve = np.minimum(curve, STEPS[-1] / gain) * gain  # the chip gets no louder
    lower, upper = _bounds(curve, CHANGE)
    wanted, volume, size = CENTERS[_steps(curve)], int(CENTERS[_steps(base * gain)[0]]), len(curve)
    if lower.max() <= upper.min():
        yield 0, 0, int(np.clip(volume, lower.max(), upper.min()))
        return
    # Straight lines from point to point of the wanted volume, so that a note's start and its end are both right.
    # As few fades as stay within what is heard, and of those the closest (Imai & Iri 1986, polygonal approximation).
    fades, errors, starts = np.full(size, size), np.full(size, np.inf), np.zeros(size, int)  # of the best way to each tick
    fades[0] = errors[0] = 0
    for at in range(size - 1):
        ticks = np.arange(1.0, size - at)  # floats, because sums of squares overflow the 32-bit integers of the page
        rise = wanted[at + 1:] - wanted[at]
        slope = rise / ticks
        low = np.maximum.accumulate((lower[at + 1:] - wanted[at]) / ticks)
        high = np.minimum.accumulate((upper[at + 1:] - wanted[at]) / ticks)
        error = errors[at] + np.cumsum(rise ** 2) - 2 * slope * np.cumsum(rise * ticks) + slope ** 2 * np.cumsum(ticks ** 2)
        count, known = fades[at] + (rise != 0), fades[at + 1:]
        better = (low <= slope) & (slope <= high) & ((ticks <= MAX_FADE) | (rise == 0)) & (
            (count < known) | (count == known) & (error < errors[at + 1:]))
        for best, new in ((fades, count), (errors, error), (starts, np.full(size - 1 - at, at))):
            best[at + 1:][better] = new[better]
    points = [size - 1]
    while points[-1]:
        points.append(int(starts[points[-1]]))
    points.reverse()
    yield 0, 0, int(wanted[0])
    for at, end in zip(points, points[1:]):
        if wanted[end] != wanted[at]:  # the driver takes a fade's first step in the tick where it's written
            yield at + 1, end - at if end - at > 1 else 0, int(wanted[end])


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


def _commands(levels, tremolo=None):
    """Pack the already executable plan without changing its endpoints."""
    return tuple(Change(at, ticks, value, tremolo if i == 0 else None)
                 for i, (at, ticks, value) in enumerate(levels))


def _path(changes, size):
    """The volume at each tick that the driver makes of these commands."""
    path = np.full(size, changes[0].volume, float)
    for change in changes[1:]:
        fade = path[change.at:change.at + change.ticks]
        fade += (change.volume - fade) * np.arange(1, len(fade) + 1) / max(change.ticks, 1)
        path[change.at + change.ticks:] = change.volume
    return path.astype(int)


def volumes(lines: list[list[Written]], bank: Bank, beat: Beat) -> dict[Written, tuple[Change, ...]]:
    """An instrument has one usual volume. A note has another, or a fade, where that one isn't within what is heard."""
    notes = [note for line in lines for note in line]
    mix = _mix([note.part for note in notes])
    measured = {}
    for note in notes:
        base, curve = _measure(note, bank.instruments[note.instrument], beat, mix)
        tremolo, curve = _tremolo(note, beat, curve)
        measured[note] = base, np.sqrt(np.mean(curve ** 2)) if tremolo else base, curve, tremolo
    gain = _gain(mix, max(base for base, *_ in measured.values()))
    own, bounds, levels, players = {}, {}, {}, defaultdict(list)
    for note, (_, base, curve, tremolo) in measured.items():
        own[note] = _commands(_levels(base, curve, gain), tremolo)
        lower, upper = _bounds(np.minimum(curve * gain, STEPS[-1]), CHANGE)
        level = np.minimum([base * gain], STEPS[-1])
        levels[note] = 20 * np.log10(level[0] + 1e-12)
        (low,), (high,) = _bounds(level, SAME)
        bounds[note] = max(low, lower.max()), min(high, upper.min()), lower, upper
        players[note.instrument].append(note)

    def off(note, changes):
        return abs(LOUDNESS[changes[0].volume] - levels[note])

    def fits(note, changes):
        low, high, lower, upper = bounds[note]
        if changes == own[note] or changes[0].tremolo != own[note][0].tremolo:
            return changes == own[note]
        if len(changes) == 1:
            return low <= changes[0].volume <= high
        path = _path(changes, len(lower))
        return changes[-1].at < len(lower) and bool(((lower <= path) & (path <= upper)).all())

    def near(note, changes):  # or else a whole instrument ends up at the edge of what fits
        return fits(note, changes) * (max(0.001, 1 - off(note, changes) / SAME) if len(changes) == 1 else 1)

    def choose(times, fits, usual=()):
        """One of the usual ways if it fits as many of these times as any other, or else the closest."""
        def plain(changes):
            return -len(changes), changes in usual, -sum(off(note, changes) for note in times)
        steady = [(Change(0, 0, int(volume), tremolo),) for volume in CENTERS[1:]
                  for tremolo in dict.fromkeys(own[note][0].tremolo for note in times)]
        return alike(times, dict.fromkeys([*steady, *(own[note] for note in times)]), fits, plain)

    usual = {instrument: set(choose(notes, near).values()) for instrument, notes in players.items()}
    result = {}
    for times in places(lines, beat, bank):
        result |= choose(times, fits, usual[times[0].instrument])
    return result
