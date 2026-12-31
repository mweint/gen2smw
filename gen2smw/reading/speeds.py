"""Find out how fast each drum hit plays its samples, and when that changes."""

from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import pairwise

import numpy as np
from scipy.ndimage import median_filter

from gen2smw.reading.mending import UNHEARD_SAMPLES, steps_per_sample
from gen2smw.reading.vgm import FRAME, RATE, Run

SPEED_SLACK = 1.05  # hits whose speeds differ less than this have the same one
CLOSE = 1.015  # if a hit changes its speed, this much is a change
SAME = 1.01  # and speeds of several such hits that differ less than this are the same
FEWEST = 16  # samples that show the speed in a frame
PAUSE = 4  # if a sample takes this many times as long as usual, the game stopped to do something else

Speeds = list[tuple[int, float]]  # when a hit goes to each speed, and that in Hz


def read_speeds(hits: list[Run], runs: list[Run]) -> list[Speeds]:
    """The speeds of each hit. All hits of about the same speed get the same one. `runs` is what the hits are in."""
    changing = [_changing_speeds(hit) for hit in hits]
    steady_hits = [hit for hit, speeds in zip(hits, changing) if not speeds]
    steady_runs = [run for run in runs if not _changing_speeds(run)]
    steady = _rates(steady_hits, steady_runs if len(steady_runs) == len(runs) else [*steady_runs, *steady_hits])
    alike = _alike([rate for speeds in changing for _, rate in speeds], steady)
    rates = iter(steady)
    return [[(time, alike[rate]) for time, rate in speeds] or [(hit.start, next(rates))]
            for hit, speeds in zip(hits, changing)]


def _rates(hits: list[Run], runs: Iterable[Run]) -> list[float]:
    """How fast each hit plays its samples, in Hz, if it doesn't change that."""
    speeds: list[list[tuple[float, float]]] = []  # the runs of each speed, as their usual and their average rates
    for rates in sorted((_usual_rate(run), _average_rate(run)) for run in runs if len(run.samples) >= UNHEARD_SAMPLES):
        if not speeds or rates[0] > speeds[-1][-1][0] * SPEED_SLACK:
            speeds.append([])
        speeds[-1].append(rates)
    usual = [_median(usual for usual, _ in speed) for speed in speeds]
    average = [_median(average for _, average in speed) for speed in speeds]
    return [average[_nearest(_usual_rate(hit), usual)] for hit in hits]


def _usual_rate(run: Run) -> float:
    return RATE / steps_per_sample(run)


def _average_rate(run: Run) -> float:
    steps = np.diff(run.times)
    return RATE / float(steps[steps <= PAUSE * np.median(steps)].mean())


def _median(rates: Iterable[float]) -> float:
    rates = sorted(rates)
    return rates[len(rates) // 2]


def _nearest(rate: float, rates: list[float]) -> int:
    return min(range(len(rates)), key=lambda i: abs(math.log(rates[i] / rate)))


def _alike(rates: list[float], known: list[float]) -> dict[float, float]:
    """The same rate for those that are nearly the same: one of the known ones, or else the middle one of them."""
    groups: list[list[float]] = []
    for rate in sorted(rates):
        if not groups or rate > groups[-1][0] * SAME:
            groups.append([])
        groups[-1].append(rate)
    alike = {}
    for group in groups:
        middle = _median(group)
        close = [rate for rate in known if middle / SAME <= rate <= middle * SAME]
        alike |= dict.fromkeys(group, close[_nearest(middle, close)] if close else middle)
    return alike


def _changing_speeds(run: Run) -> Speeds:
    """The speeds of a run that has several, or nothing.

    Some games are a bit too fast in a hit's first frame, or too slow in any other one while they do something else. So
    only what lasts longer counts.
    """
    steps = np.diff(run.times)
    frames = [frame for frame in np.split(np.arange(len(steps)), _frame_starts(run)) if len(frame) >= FEWEST][1:]
    if len(frames) < 3:
        return []
    usual = median_filter([_usual_step(steps[frame]) for frame in frames], 3, mode="mirror")
    if usual.max() <= usual.min() * SPEED_SLACK:
        return []
    groups = [[0]]
    for number in range(1, len(frames)):
        off = usual[number] / usual[groups[-1]].mean()
        if not 1 / CLOSE <= off <= CLOSE:
            groups.append([])
        groups[-1].append(number)
    # A frame in which the speed changes has one in between.
    groups = [group for before, group, after in zip([[], *groups], groups, [*groups[1:], []])
              if len(group) > 1 or min(len(before), len(after)) < 2]
    starts = [0, *(_change(steps, _middle(frames[one[-1]]), _middle(frames[other[0]]), usual[one[0]], usual[other[-1]])
                   for one, other in pairwise(groups))]
    return [(run.times[start], RATE / _usual_step(steps[start:end])) for start, end in pairwise([*starts, len(steps)])]


def _frame_starts(run: Run) -> np.ndarray:
    """The first sample of each frame after the run's first one."""
    times = np.array(run.times)
    return np.searchsorted(times, np.arange(run.start + FRAME, run.end, FRAME))


def _usual_step(steps: np.ndarray) -> float:
    """How many log steps a sample takes, without the moments when the game was too busy to play any."""
    return float(steps[steps <= 2 * np.median(steps)].mean())


def _middle(frame: np.ndarray) -> int:
    return int(frame[len(frame) // 2])


def _change(steps: np.ndarray, first: int, last: int, before: float, after: float) -> int:
    """The sample, from `first` until before `last`, where the steps go from one length to another."""
    between = np.minimum(steps[first:last - 1], 2 * max(before, after))
    off = (between - np.array([[before], [after]])) ** 2
    return first + int(np.append(0, np.cumsum(off[0] - off[1])).argmin())
