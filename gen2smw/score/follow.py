"""Follow a bend with as few commands as it takes: small steps within a semitone, or slides over whole ones."""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from gen2smw.score.notation import SETTLE, SIXTY_FOURTH, THIRTY_SECOND, Slide
from gen2smw.score.placed_note import PITCH_TOLERANCE, Bend


class Written(NamedTuple):
    """A bend, written down."""

    cost: float  # how many commands it takes, and a bit more if they aren't on a 32nd note
    pitch: float  # where it starts
    slides: tuple[Slide, ...]


class _Way(NamedTuple):
    """A way to follow the start of a bend. The best is the smallest, field by field."""

    cost: float
    off: float  # semitones from the bend, added up over all ticks
    at: int  # the tick it got to
    done: bool
    pitch: float  # where it is now
    start: float
    slides: tuple[Slide, ...]


def follow(bend: Bend) -> Written:
    """Write down a bend."""
    within_semitone = bend.path.max() <= math.floor(bend.path.min()) + 1
    return _small_steps(bend) if within_semitone else _slides(bend)


def _small_steps(bend: Bend) -> Written:
    """A bend within a semitone, as few steps as it takes to follow it."""
    best = [Written(0.0, 0.0, ())]  # up to each tick
    for end in range(1, len(bend.path) + 1):
        best.append(min(_last_steps(bend, best, end), key=lambda written: written.cost))
    return best[-1]


def _last_steps(bend: Bend, best: list[Written], end: int) -> Iterator[Written]:
    """The ways to get to a tick: the last step can start on any tick from which one pitch is close enough."""
    low, high = -math.inf, math.inf
    for begin in reversed(range(end)):
        low, high = max(low, bend.low[begin]), min(high, bend.high[begin])
        if low > high:
            return
        pitch = _plainest(low, high)
        between = pitch % 1 > 0
        # Going to another pitch takes a command, and so does going back to the semitone at the end.
        cost = (begin > 0 or between) + (end == len(bend.path) and between) + _off_grid(begin)
        if begin == 0:
            yield Written(cost, pitch, ())
        else:
            before = best[begin]
            yield Written(before.cost + cost, before.pitch, (*before.slides, Slide(begin, 0, pitch)))


def _plainest(low: float, high: float) -> float:
    """A pitch from `low` to `high`: a semitone if there is one, or else a sixteenth of one."""
    middle = (low + high) / 2
    for parts in (1, 16):
        pitch = round(middle * parts) / parts
        if low <= pitch <= high:
            return pitch
    return middle


def _slides(bend: Bend) -> Written:
    """A bigger bend, as few slides as it takes to follow it.

    AddmusicK only slides over whole semitones. The rest of the way is a jump when the slide starts. If that
    can't follow the bend, it may be further off.
    """
    loose = 0.0
    while True:
        written = _fewest_slides(replace(bend, low=bend.low - loose, high=bend.high + loose))
        if written:
            return written
        loose += PITCH_TOLERANCE


def _fewest_slides(bend: Bend) -> Written | None:
    """Try the cheapest ways first, until one gets to the end."""
    goals = sorted({goal for pitch in bend.path.tolist() for goal in (pitch, math.floor(pitch), math.ceil(pitch))})
    ways = [_Way(float(pitch % 1 > 0), abs(pitch - bend.path[0]), 0, False, pitch, pitch, ())
            for pitch in goals if bend.low[0] <= pitch <= bend.high[0]]
    heapq.heapify(ways)
    known = set()
    while ways:
        way = heapq.heappop(ways)
        if way.done:
            return Written(way.cost, way.start, way.slides)
        if (way.at, way.pitch) not in known:
            known.add((way.at, way.pitch))
            for longer in _longer_ways(way, bend, goals):
                heapq.heappush(ways, longer)
    return None


def _longer_ways(way: _Way, bend: Bend, goals: list[float]) -> Iterator[_Way]:
    """Stay on the pitch to the end, or slide to another semitone before it's too far off."""
    end = len(bend.path)
    until = bend.first_miss(np.full(end, way.pitch), way.at)
    if until == end:
        off = abs(bend.path - way.pitch)[way.at:].sum()
        yield way._replace(cost=way.cost + (way.pitch % 1 > 0), off=way.off + off, at=end, done=True)
    others = [goal for goal in goals if math.floor(goal) != math.floor(way.pitch)]
    for begin in range(max(way.at, SIXTY_FOURTH), min(until, end - SETTLE) + 1):
        for goal, ticks in itertools.product(others, (1, *range(SIXTY_FOURTH, end - begin + 1, SIXTY_FOURTH))):
            longer = _with_slide(way, Slide(begin, ticks, goal), bend)
            if longer:
                yield longer


def _with_slide(way: _Way, slide: Slide, bend: Bend) -> _Way | None:
    """Add a slide, if it's close enough to the bend."""
    after = slide.at + max(slide.ticks, SETTLE)
    line = _line(way.pitch, slide, len(bend.path))
    if bend.first_miss(line, way.at) < after:
        return None
    cost = 1 + (slide.pitch % 1 != way.pitch % 1) + _off_grid(slide.at)
    off = abs(bend.path - line)[way.at:after].sum()
    return way._replace(cost=way.cost + cost, off=way.off + off, at=after, pitch=slide.pitch,
                        slides=(*way.slides, slide))


def _line(pitch: float, slide: Slide, length: int) -> np.ndarray:
    """The pitch on every tick, with one slide."""
    time = np.arange(length)
    semitones = math.floor(pitch) - math.floor(slide.pitch)
    to_go = (1 - (time - slide.at + 1) / slide.ticks).clip(0)
    return np.where(time < slide.at, pitch, slide.pitch + semitones * to_go)


def _off_grid(tick: int) -> float:
    """What it costs extra to start a command on this tick: it's neater on a 32nd note, or at least on a 64th."""
    return 0.4 * (tick % THIRTY_SECOND > 0) + (tick % SIXTY_FOURTH > 0)
