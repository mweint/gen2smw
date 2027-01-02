"""Write a pitch path as a note, straight slides and a periodic vibrato."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .bars import alike, places
from .beat import Beat
from .instruments.record import Bank
from .lengths import Written
from .reading import ym2612 as ym
from .reading.vgm import RATE

STILL, MOVING = 0.10, 0.25  # semitones, audible errors at rest and in motion
HOLD = 2  # a gap longer than two ticks leaves a stationary pitch between writes
BYTE = 255  # maximum delay and slide duration


@dataclass(frozen=True)
class Bend:
    at: int
    key: int
    fraction: int
    ticks: int = 1


@dataclass(frozen=True)
class Pitch:
    bends: tuple[Bend, ...]  # first key, then slide targets
    vibrato: tuple[int, int] | None
    wait: int = 0


def pitches(lines: list[list[Written]], bank: Bank, beat: Beat) -> dict[Written, Pitch]:
    """The chip's own vibrato is there in a short note too, so one may have it where the same bar needs it in another."""
    own = {n: _pitch(n, bank.instruments[n.instrument].tuning, beat, bank.lasts[n.part]) for line in lines for n in line}
    usual = Counter((n.instrument, pitch.vibrato) for n, pitch in own.items())

    def fits(note, pitch):
        mine, chip = own[note], _chip_vibrato(note, beat)
        if pitch == mine or not (chip and pitch.vibrato and mine.vibrato in (None, chip)):
            return pitch == mine
        # One step of speed is as fine as the driver has it, so a small change of tempo can round it either way.
        (speed, depth), (other, much) = chip, pitch.vibrato
        return pitch.bends == mine.bends and pitch.wait == 0 and much == depth and abs(speed - other) <= 1

    result = {}
    for times in places(lines, beat, bank):
        result |= alike(times, dict.fromkeys(own[n] for n in times), fits,
                        lambda pitch: usual[times[0].instrument, pitch.vibrato])
    return result


def _chip_vibrato(note, beat):
    """The speed and depth of the chip's own vibrato, if the note has one."""
    source = note.part.source
    if not (getattr(source, 'lfo', 0) & ym.LFO_ON and source.patch.vibrato and source.lfo & 7 < len(ym.VIBRATO_SPEEDS)):
        return None
    hz = ym.VIBRATO_SPEEDS[source.lfo & 7]
    return round(256 * hz * beat.at(note.start)), round(256 * ym.VIBRATO_DEPTHS[source.patch.vibrato] / 100)


def _vibrato(times, path, frame):
    """Alternating extrema a half-turn apart reveal the centre, depth and phase."""
    steps = np.diff(path)
    turns = np.flatnonzero(steps[:-1] * steps[1:] < 0) + 1
    if len(turns) < 3:
        return None
    gaps = np.diff(times[turns])
    half = np.median(gaps)
    uneven = np.flatnonzero(abs(gaps - half) > 1.5 * frame)  # one rounded frame at either end
    if len(uneven):
        turns = turns[uneven[-1] + 1:]
    if len(turns) < 3:
        return None
    half, first = np.polyfit(np.arange(len(turns)), times[turns], 1)
    if half < frame or times[-1] - times[turns[-1]] > 2 * half:
        return None
    peaks = path[turns]
    high, low = sorted((np.median(peaks[::2]), np.median(peaks[1::2])), reverse=True)
    centre, depth = (high + low) / 2, (high - low) / 2
    if depth > 1 + STILL or np.max(abs(abs(peaks - centre) - depth)) > MOVING:
        return None
    rise = first + (-half / 2 if peaks[0] > centre else half / 2)
    onset = 0 if first <= half + frame else np.searchsorted(times, first - half / 2)
    return onset, centre, max(0, rise), 1 / (2 * half), depth


def _key(at, value, ticks=1):
    if abs(value - round(value)) <= STILL:
        value = round(value)
    key, fraction = divmod(round(value * 256), 256)
    return Bend(int(at), key, fraction, int(ticks))


def _slides(times, path):
    """Shortest path through the logged pitches, using straight lines inside the audible bounds."""
    n = len(path)
    if n == 1 or np.ptp(path) <= STILL:
        return (_key(0, path[0]),)
    # Endpoint tolerance narrows on a plateau. Include the last tick of a hold
    # so a jump isn't mistaken for a slope from the start of the note.
    tolerance = np.where(np.r_[np.diff(times) > HOLD, True], STILL, MOVING)
    costs = np.full(n, np.inf)
    costs[0] = 0
    parent = np.zeros(n, int)
    for i in range(n - 1):
        dt = times[i + 1:] - times[i]
        delta = path[i + 1:] - path[i]
        margin = tolerance[i + 1:]
        low = np.maximum.accumulate((delta - margin) / dt)
        high = np.minimum.accumulate((delta + margin) / dt)
        slope = delta / dt
        ok = (low <= slope) & (slope <= high) & (dt <= BYTE)
        ok[0] = True  # consecutive writes can always be a single change
        cost = costs[i] + 1
        better = np.flatnonzero(ok & (cost < costs[i + 1:]))
        parent[i + 1 + better] = i
        costs[i + 1 + better] = cost
    points = [n - 1]
    while points[-1]:
        points.append(parent[points[-1]])
    bends = [_key(0, path[0])]
    for a, b in pairwise(reversed(points)):
        prev = bends[-1]
        current = prev.key + prev.fraction / 256
        if abs(path[b] - current) <= tolerance[b]:
            continue
        # A single register jump is immediate. A run of writes is one slide.
        ticks = 1 if b == a + 1 else int(times[b] - times[a])
        at = int(times[b]) if ticks == 1 else int(times[a])
        # A jump can land on the very tick where the next slope begins.
        # Give that pitch one tick of its own before moving on.
        if len(bends) > 1 and at == prev.at:
            at += 1
            ticks -= 1
        if ticks == 1:
            bends.append(_key(at, path[b]))
            continue
        # $DD moves by whole semitones with the current fine tuning. What's left is tuned after it. A move of less than
        # a semitone that it can't make is a change of tuning halfway.
        move = path[b] - current
        step = round(move)
        in_tune = abs(move - step) <= tolerance[b]
        if step and (in_tune or abs(move) >= 1):
            bends.append(Bend(at, prev.key + step, prev.fraction, ticks))
            if not in_tune and at + ticks <= times[-1]:
                bends.append(_key(at + ticks, path[b]))
        else:
            bends.append(_key(round((times[a] + times[b]) / 2), path[b]))
    return tuple(bends)


def _pitch(note, tuning, beat, lasts):
    source = note.part.source
    # A discrete pitch needs one following tick to close its legato region
    # before a section jump. This only moves a write on a note's final tick.
    last = max(0, min(note.sounds - 1, note.ticks - 2))
    points = {}
    for time, hz in note.part.pitches:
        at = beat.ticks(note.start, (time - source.start) / RATE)
        if at < note.sounds:
            points[min(last, at)] = tuning.pitch(hz)
    ticks, path = np.array(list(points.items())).T
    times = beat.seconds(note.start, ticks)
    wave = _vibrato(times, path, beat.frame)
    vibrato, wait = None, 0
    if wave:
        onset, centre, delay, hz, depth = wave
        ticks, path = ticks[:onset + 1], np.r_[path[:onset], centre]
        wait = min(BYTE, beat.ticks(note.start, delay))
        # A small one counts too: two voices that have it at different times sound like a chorus.
        vibrato = round(256 * hz * beat.at(note.start)), min(0xF1, round(256 * depth))
    elif chip := _chip_vibrato(note, beat):
        # A whole turn is heard. A sample that has run out may be written longer.
        if min(note.sounds, beat.duration(note.start, lasts)) * chip[0] >= 256:
            vibrato = chip
    return Pitch(_slides(ticks, path), vibrato, wait)
