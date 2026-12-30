"""Follow a bend with as few commands as it takes: small steps within a semitone, or slides over whole ones."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.tuning import PITCH_TOLERANCE
from gen2smw.score.notation import LONGEST_SLIDE, SETTLE, SIXTY_FOURTH, THIRTY_SECOND, Slide, ticks_late
from gen2smw.score.placed_note import Bend

PITCH_STEPS = 256  # in a semitone


class Written(NamedTuple):
    """A bend, written down."""

    cost: float  # how many commands it takes, and a bit more if they aren't on a 32nd note
    pitch: float  # where it starts
    slides: tuple[Slide, ...]


class _Way(NamedTuple):
    """A way to follow a bend up to some tick. The best is the smallest, field by field."""

    cost: float
    off: float  # semitones from the bend, added up over all ticks
    start: float  # the pitch
    slides: tuple[Slide, ...]
    late: int = 0  # how many ticks late AddmusicK reads the last slide

    def late_at(self, tick: int) -> int:
        """How late it would read one that comes next, at some tick."""
        return ticks_late(self.slides[-1], self.late, tick) if self.slides else 0


_Ways = dict[float, _Way]  # by the pitch where they are


class _PossibleSlides(NamedTuple):
    """Slides that start on the same tick, one after another."""

    ticks: list[int]
    goals: list[float]
    until: list[int]  # the ticks until each is too far off, if it stays at its goal
    off: np.ndarray  # how far each is off, added up until each tick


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
    """Go through the ticks once, and keep only the best way to each pitch."""
    end = len(bend.path)
    pitches = bend.path.tolist()
    goals = np.array(sorted({goal for pitch in pitches for goal in (pitch, math.floor(pitch), math.ceil(pitch))}))
    is_near = (bend.low[:, None] <= goals) & (goals <= bend.high[:, None])  # by tick and goal
    arriving: list[_Ways] = [{} for _ in range(end + 1)]  # by the tick when a slide is over
    waiting = {pitch: _Way(float(pitch % 1 > 0), 0.0, pitch, ()) for pitch in goals[is_near[0]].tolist()}
    for tick in range(end):
        if tick >= SIXTY_FOURTH:
            by_start: dict[tuple[int, int], list[tuple[float, _Way]]] = {}
            for pitch, way in (*waiting.items(), *arriving[tick].items()):
                late = way.late_at(tick)
                if not late or _stays_close(bend, way, pitch, tick + late):
                    by_start.setdefault((math.floor(pitch), late), []).append((pitch, way))
            for (floor, late), ways in by_start.items():
                if tick + late > end - SETTLE:
                    continue
                slides = _possible_slides(bend, tick, late, floor, goals, is_near)
                for pitch, way in ways:
                    _add_slides(bend, way, pitch, tick, late, slides, arriving)
        _keep_best(waiting, arriving[tick])
        low, high, path = bend.low[tick], bend.high[tick], pitches[tick]
        waiting = {pitch: way._replace(off=way.off + abs(path - pitch)) for pitch, way in waiting.items()
                   if low <= pitch <= high}
    _keep_best(waiting, arriving[end])
    done = [way._replace(cost=way.cost + (pitch % 1 > 0)) for pitch, way in waiting.items()]
    return Written(min(done).cost, min(done).start, min(done).slides) if done else None


def _keep_best(ways: _Ways, others: _Ways) -> None:
    for pitch, way in others.items():
        ways[pitch] = min(ways.get(pitch, way), way)


def _stays_close(bend: Bend, way: _Way, pitch: float, until: int) -> bool:
    """Whether a way is close enough until some tick if it stays where it is after its last slide."""
    over = way.slides[-1].at + way.late + max(way.slides[-1].ticks, SETTLE)
    return bool(((bend.low[over:until] <= pitch) & (pitch <= bend.high[over:until])).all())


def _possible_slides(bend: Bend, begin: int, late: int, floor: int, goals: np.ndarray,
                     is_near: np.ndarray) -> _PossibleSlides:
    """The slides that stay close enough to a bend, from a pitch in the semitone above `floor`.

    If they start `late`, the slide before still goes on until then.
    """
    longest = min(len(bend.path) - begin - late, LONGEST_SLIDE)
    options = np.array([1, *range(SIXTY_FOURTH, longest + 1, SIXTY_FOURTH)])
    # Within a semitone, a slide of one tick is a jump.
    leaves = np.floor(goals) != floor
    option, goal = np.nonzero(is_near[begin + late + options - 1] & (leaves | (options[:, None] == 1)))
    ticks, goal = options[option], goals[goal]
    # Most of them already miss the bend in one of these places, which is faster to find out than the whole way.
    for part in (0, 0.5, 0.25, 0.75):
        time = (ticks * part).astype(int)
        line = _line(time, ticks, goal, floor)
        tick = begin + late + time
        is_close = (bend.low[tick] <= line) & (line <= bend.high[tick])
        ticks, goal = ticks[is_close], goal[is_close]
    times = slice(begin, begin + late + max(ticks.max(initial=0), SETTLE))
    path, low, high = bend.path[times], bend.low[times], bend.high[times]
    lines = _line(np.arange(len(path)) - late, ticks[:, None], goal[:, None], floor)
    lines[:, :late] = path[:late]
    misses = np.append((lines < low) | (lines > high), np.ones((len(lines), 1), bool), axis=1)
    return _PossibleSlides(ticks.tolist(), goal.tolist(), misses.argmax(axis=1).tolist(),
                           np.cumsum(abs(path - lines), axis=1))


def _line(time: np.ndarray, ticks: np.ndarray, goal: np.ndarray, floor: int) -> np.ndarray:
    """The pitch at some time after a slide starts from the semitone above `floor`.

    AddmusicK rounds what it adds on each tick down to a 256th of a semitone, and jumps the rest of the way at the end.
    """
    far = np.floor(goal) - floor
    steps = np.sign(far) * (abs(far) * PITCH_STEPS // ticks) / PITCH_STEPS * (time + 1)
    return goal + np.where(time + 1 < ticks, steps - far, 0)


def _add_slides(bend: Bend, way: _Way, pitch: float, begin: int, late: int, possible: _PossibleSlides,
                arriving: list[_Ways]) -> None:
    """Go on from a way with each slide that is possible, if that's better than what gets to the same place so far."""
    off_grid = _off_grid(begin)
    for index, (ticks, goal, until) in enumerate(zip(possible.ticks, possible.goals, possible.until)):
        needs = max(ticks, SETTLE + late)
        is_close = late + max(ticks, SETTLE) <= until
        if is_close and not (late and _is_bent_too_early(bend, pitch, goal, begin + late - 1)):
            cost, off = way.cost + 1 + (goal % 1 != pitch % 1) + off_grid, float(possible.off[index, needs - 1])
            longer = _Way(cost, way.off + off, way.start, (*way.slides, Slide(begin, ticks, goal)), late)
            ways = arriving[begin + needs]
            ways[goal] = min(ways.get(goal, longer), longer)


def _is_bent_too_early(bend: Bend, pitch: float, goal: float, tick: int) -> bool:
    """Whether the $EE of a slide that is read late is heard too much. The end of the slide before already plays it."""
    return not bend.low[tick] <= math.floor(pitch) + goal % 1 <= bend.high[tick] and goal % 1 != pitch % 1


def _off_grid(tick: int) -> float:
    """What it costs extra to start a command on this tick: it's neater on a 32nd note, or at least on a 64th."""
    return 0.4 * (tick % THIRTY_SECOND > 0) + (tick % SIXTY_FOURTH > 0)
