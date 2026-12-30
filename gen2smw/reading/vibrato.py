"""Recognize vibrato that a game makes itself, by moving a note's pitch on every frame.

The pitch goes up and down in a straight line, so it's a triangle wave, or in some games a sine wave. In a song, the
vibrato always starts at the same place in that wave, whatever the note. A `path` is how many cents a note is from its
first pitch on each frame.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import pairwise
from typing import NamedTuple

import numpy as np

ROUNDING = 4  # cents that a pitch may be off, because the chip rounds it
SHALLOWEST, DEEPEST = 3.5, 108  # cents; less can't be heard, and AddmusicK can't do more
SINE_DEPTH = 0.88  # of the triangle wave that never gets far from it
SHORTEST_TURN, LONGEST_TURN = 3, 25  # frames
FEWEST_TURNS = 1.5  # anything less can also be a bend, unless other notes have the same vibrato
FEWEST_WITH_OTHERS = 0.6  # even if they do
SAME_SPEED, SAME_LEAD = 1.03, 0.75  # the lead is in frames


class Vibrato(NamedTuple):
    hz: float
    cents: float  # how far it goes up and down, as a triangle wave
    wait: float = 0.0  # seconds from the start of a note until it first goes up
    center: float = 0.0  # cents from the note's pitch to the middle of the wave

    def after(self, seconds: float) -> Vibrato:
        """The same vibrato for a note that starts later."""
        wait = self.wait - seconds
        return self._replace(wait=wait if wait >= 0 else wait % (1 / self.hz))

    def starts_over_as(self, after: Vibrato | None) -> bool:
        """Whether the vibrato after it is the same one again."""
        return after is not None and (self.hz, self.cents) == (after.hz, after.cents)


class Swing(NamedTuple):
    """The part of a vibrato that is the same in all notes, in frames."""

    turn: float
    lead: float  # from where it starts until it goes up through the middle
    is_sine: bool

    def line(self, frames: int) -> np.ndarray:
        """The wave on the first frames, from -1 to 1."""
        return _wave((np.arange(frames) - self.lead) / self.turn, self.is_sine)

    def is_like(self, other: Swing) -> bool:
        return (abs(math.log(self.turn / other.turn)) < math.log(SAME_SPEED)
                and abs(self.lead - other.lead) < SAME_LEAD)


class Wave(NamedTuple):
    """A part of a path that goes up and down, in frames and cents."""

    start: int
    end: int
    swing: Swing
    cents: float
    center: float
    restarts: tuple[int, ...] = ()  # the frames where it starts over from another place in its turn

    def goes_on_in(self, after: Wave) -> bool:
        """Whether another wave is the same vibrato, even if that starts over."""
        return (self.end == after.start and self.swing == after.swing
                and max(abs(self.cents - after.cents), abs(self.center - after.center)) <= ROUNDING)

    def is_in_step_with(self, after: Wave) -> bool:
        """Whether a wave with the same swing starts after whole turns of this one."""
        turn = self.swing.turn
        return abs((after.start - self.start + turn / 2) % turn - turn / 2) < SAME_LEAD

    def covers(self, pitches: np.ndarray) -> bool:
        """Whether some pitches are no higher or lower than the wave goes."""
        return bool((abs(pitches - self.center) <= self.cents + ROUNDING).all())


def find_waves(paths: list[np.ndarray]) -> list[list[Wave]]:
    """The vibrato in each of a song's paths. What isn't part of a wave is a bend, or steady."""
    swings = _swings(min((_all_clear_waves(paths, is_sine) for is_sine in (False, True)), key=_off_on_average))
    return [_joined(path, _waves(path, swings)) for path in paths]


def _all_clear_waves(paths: list[np.ndarray], is_sine: bool) -> list[tuple[np.ndarray, Wave]]:
    return [(path, wave) for path in paths for wave in _clear_waves(path, is_sine)]


def _off_on_average(clear: list[tuple[np.ndarray, Wave]]) -> float:
    """How far paths get from their waves. That's much less if these have the shape that the game uses."""
    return float(np.mean([_most_off(path, wave) for path, wave in clear])) if clear else math.inf


def _swings(clear: list[tuple[np.ndarray, Wave]]) -> list[Swing]:
    """The different swings of some waves. The longest waves show them best."""
    swings: list[Swing] = []
    for wave in sorted((wave for _, wave in clear), key=lambda wave: wave.end - wave.start, reverse=True):
        if not any(wave.swing.is_like(swing) for swing in swings):
            swings.append(wave.swing)
    return swings


def _clear_waves(path: np.ndarray, is_sine: bool) -> Iterator[Wave]:
    """The parts of a path that turn so regularly, and for so long, that they can't be anything else."""
    turns = _turns(path, is_sine)
    first = 0
    while first + 2 < len(turns):
        last = _regular_until(path, turns, first, is_sine)
        # The depth can change after some of them.
        waves = ((end, _regular_wave(path, turns[first:end + 1], is_sine)) for end in range(last, first + 1, -1))
        last, wave = next(((end, wave) for end, wave in waves if wave), (last, None))
        if wave:
            yield wave
        first = max(last, first + 1)


def _turns(path: np.ndarray, is_sine: bool) -> list[int]:
    """The frames where a path is highest or lowest before it turns around. A sine wave can stay there for a frame."""
    steps = np.diff(path)
    moving = np.flatnonzero(steps)
    return [int(before) + 1 for before, after in pairwise(moving)
            if after <= before + 1 + is_sine and steps[before] * steps[after] < 0]


def _regular_until(path: np.ndarray, turns: list[int], first: int, is_sine: bool) -> int:
    """The last turn of a path up to which they are equally far apart."""
    last = first + 1
    while last + 1 < len(turns):
        times = _exact_turns(path, turns[first:last + 2], is_sine)
        gaps = np.diff(times)
        if gaps.max() - gaps.min() > 1 or not SHORTEST_TURN <= 2 * gaps.mean() <= LONGEST_TURN:
            break
        last += 1
    return last


def _exact_turns(path: np.ndarray, turns: list[int], is_sine: bool) -> np.ndarray:
    """When a path really turns, between two frames. It's where the lines before and after would meet.

    A sine wave is nearly a parabola there.
    """
    middle = np.array(turns)
    if is_sine:
        before, after = path[middle] - path[middle - 1], path[middle] - path[middle + 1]
        return middle + (before - after) / (2 * (before + after))
    slope = np.median(abs(np.diff(path[turns[0]:turns[-1] + 1])))
    is_high = path[middle] > path[middle - 1]
    return middle + (path[middle + 1] - path[middle - 1]) / (2 * slope) * np.where(is_high, 1, -1)


def _regular_wave(path: np.ndarray, turns: list[int], is_sine: bool) -> Wave | None:
    """The wave with these turns, for as long as the path follows it."""
    times = _exact_turns(path, turns, is_sine)
    half_turn, first = np.polyfit(np.arange(len(times)), times, 1)
    first_is_low = path[turns[0]] < path[turns[0] - 1]
    goes_up = first + (0.5 if first_is_low else -0.5) * half_turn
    start, end = turns[0], turns[-1]
    line = _wave((np.arange(len(path)) - goes_up) / (2 * half_turn), is_sine)
    cents, center = np.polyfit(line[start:end + 1], path[start:end + 1], 1)
    off = np.flatnonzero(abs(path - center - cents * line) > ROUNDING)
    if cents < SHALLOWEST or ((start <= off) & (off <= end)).any():
        return None
    start = max(off[off < start], default=-1) + 1
    while 0 < start and path[start] == path[start - 1]:
        start += 1  # it only starts where the pitch moves
    end = min(off[off > end], default=len(path))
    if end - start < FEWEST_TURNS * 2 * half_turn:
        return None
    lead = (goes_up - start + half_turn / 2) % (2 * half_turn) - half_turn / 2
    return Wave(int(start), int(end), Swing(float(2 * half_turn), float(lead), is_sine), float(cents), float(center))


def _waves(path: np.ndarray, swings: list[Swing]) -> Iterator[Wave]:
    """Cover a path with waves of these swings, as far as they go."""
    turns = _turns(path, any(swing.is_sine for swing in swings))
    frame, before = 0, None
    while turns and swings and frame < turns[-1]:
        soon = [swing for swing in swings if any(frame < turn <= frame + swing.turn for turn in turns)]
        waves = [_wave_from(path, frame, swing) for swing in soon]
        # If two swings suit it, it's more likely the one that is there already.
        best = max((wave for wave in waves if wave), default=None,
                   key=lambda wave: (wave.end, wave.swing == before, -_most_off(path, wave)))
        if best:
            yield best
        frame, before = (best.end, best.swing) if best else (frame + 1, None)


def _wave_from(path: np.ndarray, start: int, swing: Swing) -> Wave | None:
    """The wave with this swing that starts on some frame, if the path follows one for long enough."""
    if 0 < start and path[start] == path[start - 1]:
        return None  # nothing starts here
    rest = path[start:]
    line = swing.line(len(rest))
    known, end = 0, min(math.ceil(FEWEST_WITH_OTHERS * swing.turn), len(rest))
    while known < end:
        known = end
        if known < 4:
            return None
        cents, center = np.polyfit(line[:known], rest[:known], 1)
        end = int(np.append(abs(rest - center - cents * line) > ROUNDING, True).argmax())
    is_long = end == len(rest) or end >= FEWEST_WITH_OTHERS * swing.turn
    if not is_long or cents < SHALLOWEST:
        return None
    return Wave(start, start + end, swing, float(cents), float(center))


def _most_off(path: np.ndarray, wave: Wave) -> float:
    line = wave.swing.line(wave.end - wave.start)
    return float(abs(path[wave.start:wave.end] - wave.center - wave.cents * line).max())


def _joined(path: np.ndarray, waves: Iterator[Wave]) -> list[Wave]:
    """Put waves together that are one vibrato, and leave out those that AddmusicK can't play."""
    joined: list[Wave] = []
    for wave in waves:
        if joined and abs(joined[-1].center - wave.center) <= ROUNDING:
            joined[-1] = _up_to(wave.start, path, joined[-1])
        joined.append(wave)
    joined[-1:] = [_up_to(len(path), path, wave) for wave in joined[-1:]]
    return [*_as_one([wave for wave in joined if wave.cents <= DEEPEST
                      and (wave.end == len(path) or wave.end - wave.start >= wave.swing.turn)])]


def _up_to(end: int, path: np.ndarray, wave: Wave) -> Wave:
    """The wave with what is left until some frame, if that's short and no further off than the wave goes."""
    is_rest = end - wave.end <= wave.swing.turn / 2 and wave.covers(path[wave.end:end])
    return wave._replace(end=end) if is_rest else wave


def _as_one(waves: list[Wave]) -> Iterator[Wave]:
    """The same waves, but those that are one vibrato that starts over are one: AddmusicK's can't, within a note."""
    for index, wave in enumerate(waves):
        if index and waves[index - 1].goes_on_in(wave):
            continue
        end, last, restarts = wave.end, wave, []
        for before, after in pairwise(waves[index:]):
            if not before.goes_on_in(after):
                break
            end = after.end
            if not last.is_in_step_with(after):
                last = after
                restarts.append(after.start)
        yield wave._replace(end=end, restarts=tuple(restarts))


def _wave(turns: np.ndarray, is_sine: bool) -> np.ndarray:
    """A triangle wave from -1 to 1 that starts at 0 and goes up, or the sine wave that is closest to it."""
    if is_sine:
        return SINE_DEPTH * np.sin(2 * np.pi * turns)
    return 1 - abs((turns + 0.25) % 1 * 4 - 2)
