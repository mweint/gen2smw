"""Find where a song changes its tempo, and to which one.

A tempo starts on a note and lasts a whole number of eighths, so how long it lasts says exactly what it can be. The
ways to divide the song like that are tried from note to note. The right one makes the times of the notes the most
likely, although every change counts against it.

All times here are in the game's frames.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from gen2smw.score.notation import QUARTER, SIXTEENTH, SIXTY_FOURTH, THIRTY_SECOND
from gen2smw.score.tempo import FASTEST, PARTS, SLOWEST, likelihoods

TOGETHER = 0.6  # frames; notes that start closer to each other than this count as one
# How many of the notes start on a multiple of so many ticks because it is one, in a quarter without triplets and with
STRAIGHT = {QUARTER: 0.10, QUARTER // 2: 0.10, SIXTEENTH: 0.55, THIRTY_SECOND: 0.17, SIXTY_FOURTH: 0.03}
TRIPLETS = {QUARTER: 0.10, QUARTER // 3: 0.30, QUARTER // 6: 0.50, QUARTER // 12: 0.05}
IN_TRIPLETS = 0.25  # how many of the quarters are

TEMPOS = np.geomspace(FASTEST, SLOWEST, 1000)  # frames per sixteenth
OTHER = 0.03  # how much two tempos have to differ, or else they're the same
SAME_BEAT, EXACTLY = (3 / 2, 2 / 3, 4 / 3, 3 / 4), 0.01  # so many times as fast isn't another one either
LATE = np.arange(-2, 3) / 3  # how many frames late the beat can be after the first note
FIRST_NOTES, FIRST_FRAMES = 16, 480  # the most that a tempo is found from, before it's tried on more notes
MOST_TEMPOS = 6  # to try from each note on
TRIES, FINENESS = 12, 0.001  # and how many a bit slower and faster than each, and how much
AHEAD, GO_ON = 8, 0.7  # a tempo doesn't end where so many notes after it still fit it this well on average

# How likely something is, as a logarithm
CHANGE = 7.0  # is taken off for each change of the tempo
DOUBLE = 15.0  # and this times how many times it's doubled or halved
UNEVEN = {8: 0.0, 4: 1.0, 2: 2.5, 1: 3.5}  # and this, by which numbers of eighths the time before is a multiple of
SHORT = 8  # eighths; the tempo can change again in the same direction after these, for half as much
WORSE = 7.0  # what is so much less likely than the best isn't tried any further
FAILED = 25.0  # after losing this much, a tempo can't still be the same


class Tempo(NamedTuple):
    """A part of the song that has one tempo."""

    start: float  # frames
    sixteenth: float  # frames
    eighths: int  # how long it lasts, or 0 if the song ends in it
    fit: float  # how likely it makes its notes on average, compared with ones that can be anywhere, as a logarithm


class _Part(NamedTuple):
    """How the song could go on in one tempo from some note."""

    stop: int  # the number of the note that comes after it
    sixteenth: float
    eighths: int
    likelihood: float


class _Way(NamedTuple):
    """The best way to get to some note."""

    likelihood: float
    start: int  # the number of the note that its last tempo starts on
    sixteenth: float  # in that tempo
    eighths: int
    before: _Way | None  # how it got there

    def can_change_to(self, sixteenth: float) -> bool:
        """Whether this is another tempo, not the same one or the same beat counted another way."""
        change = sixteenth / self.sixteenth  # nan for the first tempo, which isn't close to anything
        return not (abs(change - 1) <= OTHER or any(abs(change / same - 1) <= EXACTLY for same in SAME_BEAT))

    def cost_of(self, sixteenth: float) -> float:
        """What it costs to change to this tempo."""
        if self.before is None:
            return 0.0
        change = math.log2(sixteenth / self.sixteenth)
        goes_on = self.before.before and change * math.log2(self.sixteenth / self.before.sixteenth) > 0
        if goes_on and self.eighths <= SHORT:
            return CHANGE / 2 + DOUBLE * abs(change)
        return CHANGE + DOUBLE * abs(change) + next(cost for size, cost in UNEVEN.items() if self.eighths % size == 0)


_Ways = dict[tuple[int, int], _Way]  # by how many eighths after a quarter they end, and about their last tempo


def find_tempos(starts: np.ndarray, end: float | None) -> list[Tempo]:
    """The tempos, first to last. There are none if the song can't be divided like that.

    `starts` has the frames when the notes start, in order, and `end` when one of them comes again if the song loops.
    """
    starts = starts[np.append(True, np.diff(starts) > TOGETHER)]
    tables = _table(STRAIGHT), _table(TRIPLETS)
    ways: list[_Ways] = [{} for _ in range(len(starts) + 1)]  # up to each note
    ways[0][0, 0] = _Way(0.0, 0, math.nan, 0, None)
    for place in range(len(starts)):
        best = max((way.likelihood for way in ways[place].values()), default=0.0)
        for eighth in 0, 1:
            here = [way for (after, _), way in ways[place].items() if after == eighth and way.likelihood > best - WORSE]
            for sixteenth in _likely_tempos(starts[place:], eighth, tables) if here else []:
                able = [way for way in here if way.can_change_to(sixteenth)]
                for part in _parts_in(sixteenth, starts, place, eighth, end, tables) if able else []:
                    _go_on(able, part, place, ways[part.stop], (eighth + part.eighths) % 2)
    return _tempos(max(ways[-1].values(), key=lambda way: way.likelihood), starts, end) if ways[-1] else []


def _go_on(ways: list[_Way], part: _Part, place: int, known: _Ways, eighth: int) -> None:
    """Go on with this part from the best of some ways to a place, unless there's a better way to its end."""
    before = max(ways, key=lambda way: way.likelihood - way.cost_of(part.sixteenth))
    likelihood = before.likelihood - before.cost_of(part.sixteenth) + part.likelihood
    key = eighth, round(math.log(part.sixteenth) / OTHER * 4)
    if key not in known or known[key].likelihood < likelihood:
        known[key] = _Way(likelihood, place, part.sixteenth, part.eighths, before)


def _tempos(way: _Way, starts: np.ndarray, end: float | None) -> list[Tempo]:
    """The tempos of a way, first to last. How long one lasts says best how fast it is."""
    tempos: list[Tempo] = []
    until, stop = end, len(starts)
    while way.before:
        start = float(starts[way.start])
        sixteenth = (until - start) / (2 * way.eighths) if way.eighths else way.sixteenth
        likelihood = way.likelihood - way.before.likelihood + way.before.cost_of(way.sixteenth)
        tempos.append(Tempo(start, sixteenth, way.eighths, likelihood / (stop - way.start)))
        until, stop, way = start, way.start, way.before
    return tempos[::-1]


def _table(shares: dict[int, float]) -> np.ndarray:
    """How likely a note is in each of TEMPOS, at each place in a quarter and right after it, in one long row."""
    in_quarter = np.array([likelihoods(sixteenth / SIXTEENTH, shares) for sixteenth in TEMPOS])
    return np.append(in_quarter, in_quarter[:, :1], axis=1).ravel()


def _likely_tempos(starts: np.ndarray, eighth: int, tables: tuple[np.ndarray, ...]) -> list[float]:
    """The tempos that make the next few notes the most likely."""
    times = starts - starts[0]
    near = times[:max(np.searchsorted(times, FIRST_FRAMES), 2)][:FIRST_NOTES]
    fits = _fit(near, eighth, TEMPOS, tables).max(1)
    found: list[float] = []
    for number in fits.argsort()[::-1].tolist():
        if len(found) == MOST_TEMPOS or fits[number] < fits.max() - WORSE:
            break
        if all(abs(TEMPOS[number] / other - 1) > OTHER for other in found):
            found.append(float(TEMPOS[number]))
    return found


def _parts_in(sixteenth: float, starts: np.ndarray, place: int, eighth: int, end: float | None,
              tables: tuple[np.ndarray, ...]) -> Iterator[_Part]:
    """The parts that start with a note and are in about this tempo."""
    times = starts[place:] - starts[place]
    ends = times[1:] if end is None else np.append(times[1:], end - starts[place])
    sixteenths, fits = _follow(times, eighth, sixteenth, tables)
    fits = fits.max(1)
    best = fits.max(0)
    for last, stop in enumerate(ends[:len(best)].tolist()):
        ahead = min(last + AHEAD, len(best) - 1)
        if best[ahead] - best[last] > GO_ON * (ahead - last) and place + last + 1 < len(starts):
            continue
        for eighths in sorted({*np.round(stop / (2 * sixteenths)).astype(int).tolist()}):
            able = abs(stop - 2 * eighths * sixteenths) < 1
            if eighths and able.any():
                likelihood = np.where(able, fits[:, last], -np.inf)
                number = likelihood.argmax()
                yield _Part(place + last + 1, float(sixteenths[number]), eighths, float(likelihood[number]))
    if end is None and len(best) == len(times):
        yield _Part(len(starts), float(sixteenths[fits[:, -1].argmax()]), 0, float(best[-1]))


def _follow(times: np.ndarray, eighth: int, sixteenth: float,
            tables: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The tempos around this one that fit the longest, and how well they do, up to the last note that any of them fits.

    The more notes there are, the finer the tempos have to be told apart.
    """
    apart, count = FINENESS, FIRST_NOTES
    sixteenths = sixteenth * (1 + apart * np.arange(-TRIES, TRIES + 1))
    while True:
        fits = _fits(times[:count], eighth, sixteenths, tables)
        best = fits.max((0, 1))
        failed = np.maximum.accumulate(best) - best > FAILED
        if failed.any():
            return sixteenths, fits[:, :, :failed.argmax()]
        if count >= len(times):
            return sixteenths, fits
        able = sixteenths[fits[:, :, -1].max(1) > best[-1] - WORSE]
        count *= 2
        parts = math.ceil(apart * times[:count][-1] / 0.5)
        apart /= parts
        finer = 1 + apart * np.arange(-(parts // 2), parts // 2 + 1)
        sixteenths = np.unique(np.outer(able, finer).round(12))


def _fit(times: np.ndarray, eighth: int, sixteenths: np.ndarray, tables: tuple[np.ndarray, ...]) -> np.ndarray:
    """How likely a few notes are together, for every tempo (rows) and every time in LATE (columns).

    The first note is on a quarter or an `eighth` after it. Each quarter either has triplets or doesn't.
    """
    places, is_first = _in_quarters(times, eighth, sixteenths)
    firsts = np.flatnonzero(is_first[:, :, :-1])
    straight, triplets = (np.multiply.reduceat(table[places].ravel(), firsts) for table in tables)
    quarters = (1 - IN_TRIPLETS) * straight + IN_TRIPLETS * triplets
    starts = np.flatnonzero(firsts % len(times) == 0)
    return np.log(np.multiply.reduceat(quarters, starts)).reshape(len(sixteenths), len(LATE))


def _fits(times: np.ndarray, eighth: int, sixteenths: np.ndarray, tables: tuple[np.ndarray, ...]) -> np.ndarray:
    """The same for the notes up to each one. There can be so many that it has to add up logarithms."""
    places, is_first = _in_quarters(times, eighth, sixteenths)
    first = np.maximum.accumulate(np.where(is_first[:, :, :-1], np.arange(places.size).reshape(places.shape), 0), axis=2)
    kinds = []
    for table, share in zip(tables, (1 - IN_TRIPLETS, IN_TRIPLETS)):
        each = np.log(table[places])
        total = np.cumsum(each, axis=2)
        kinds.append(total - (total - each).ravel()[first] + math.log(share))
    straight, triplets = kinds
    in_quarter = np.maximum(straight, triplets) + np.log1p(np.exp(-abs(straight - triplets)))
    whole_quarters = np.cumsum(np.where(is_first[:, :, 1:], in_quarter, 0), axis=2)
    before = np.where(first % len(times) > 0, whole_quarters.ravel()[first - 1], 0)
    return before + in_quarter


def _in_quarters(times: np.ndarray, eighth: int, sixteenths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The place of each note in a table, and whether it's the first one in its quarter, as is what comes after them."""
    rows = np.round(np.log(sixteenths / FASTEST) / np.log(TEMPOS[1] / TEMPOS[0])).astype(int).clip(0, len(TEMPOS) - 1)
    quarters = (times - LATE[:, None]) / (4 * sixteenths[:, None, None]) + eighth / 2
    places = ((quarters - np.floor(quarters)) * PARTS).astype(int) + rows[:, None, None] * (PARTS + 1)
    numbers = np.floor(quarters + 1 / QUARTER)  # a note that is a tick early is in the next quarter too
    is_first = np.ones((len(sixteenths), len(LATE), len(times) + 1), bool)
    is_first[:, :, 1:-1] = numbers[:, :, 1:] != numbers[:, :, :-1]
    return places, is_first
