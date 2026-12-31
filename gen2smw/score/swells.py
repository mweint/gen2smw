"""Follow how a game changes the volume and the speakers of a note while it's held, with as few commands as it takes."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.instrument import Instrument
from gen2smw.reading import vgm
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.held_sound import Volumes
from gen2smw.reading.song import Sound
from gen2smw.reading.ym2612 import ATTENUATION_STEP, SILENT_ATTENUATION
from gen2smw.score.notation import LONGEST_SLIDE, SIXTY_FOURTH, THIRTY_SECOND, SideChange, Swell
from gen2smw.score.placed_note import Loudness, PlacedNote

NEAR = 1.5  # dB that a note may be louder or softer than in the game
FAINTEST = 30  # dB below its loudest; it doesn't matter how much softer a note gets
LEVEL_STEP = 0.5  # dB between the volumes to choose from
TIE_COST = 0.3  # of a command that needs a tie for itself
SWELL_COST = 0.1  # how much rather to set a volume at once, if that takes as many commands as a swell
OFF_COST = 0.01  # for each dB that a note is off, so that of the ways with as few commands the closest one is taken
MOMENTS = 9  # how often to look on each tick
PER_TICK = 0.1  # how much that counts on each tick, compared with where a command goes to
Ticks = Callable[[float], float]  # how many there are in so many seconds from the start of a note on


def side_changes(sound: Sound, ticks: Ticks, frame: float) -> tuple[SideChange, ...]:
    """When a sound goes to other speakers. `frame` is how many ticks one of the game lasts."""
    changes = {}
    for after, speakers in sound.sides[1:]:
        at = ticks(after / vgm.RATE)
        on_64th = round(at / SIXTY_FOURTH) * SIXTY_FOURTH
        changes[max(on_64th if abs(on_64th - at) <= frame else round(at), 1)] = speakers
    return tuple(SideChange(at, speakers) for at, speakers in changes.items())


def loudness(sound: Sound, instrument: Instrument, louder: float, sides: tuple[SideChange, ...], ticks: Ticks,
             frame: float, room: float) -> Loudness | None:
    """How loud a sound has to be on each of up to `room` ticks, if its instrument doesn't do that by itself.

    `louder` is how many dB louder than in the game that is.
    """
    volumes = sound.volumes if isinstance(sound, Note) else ()
    if not (volumes or sides or instrument.correction or louder):
        return None
    length = max(min(room, math.ceil(ticks((sound.end - sound.start) / vgm.RATE))), 1)
    # In the middle of each tick, and from a frame before it to a frame after it
    moments = np.arange(length) + np.array([0.5, *np.linspace(-frame, 1 + frame, MOMENTS)])[:, None]
    softer = _softer(volumes, instrument, ticks, moments.clip(0, length)) + louder
    faintest = softer.min() + FAINTEST
    on_time, softest, loudest = softer[0], softer.max(axis=0), softer.min(axis=0)
    usual = np.full(length, float(instrument.volume))
    for side in sides:
        usual[side.at:] = replace(instrument, speakers=side.speakers).volume
    path, low, high = (usual * 10 ** (-decibels / 40) for decibels in (  # AddmusicK squares v
        np.minimum(on_time, faintest), np.where(softest > faintest, math.inf, softest + NEAR),
        np.minimum(loudest, faintest) - NEAR))
    return Loudness(path, low, high, frozenset([0, *(side.at for side in sides)]))


def _softer(volumes: Volumes, instrument: Instrument, ticks: Ticks, moments: np.ndarray) -> np.ndarray:
    """How many dB softer a note is than its loudest at some moments, in ticks."""
    volumes = volumes or ((0, 0),)
    starts = np.array([ticks(after / vgm.RATE) for after, _ in volumes])
    softer = np.array([ATTENUATION_STEP * steps if steps < SILENT_ATTENUATION else math.inf for _, steps in volumes])
    in_game = softer[np.searchsorted(starts, moments, "right").clip(1) - 1]
    return in_game - instrument.corrected_by(moments / ticks(1.0))


class _Shared(NamedTuple):
    """How loud several notes are."""

    loudness: Loudness
    written: Written
    indexes: list[int]  # of the notes


class Written(NamedTuple):
    """Changes of the volume, written down."""

    cost: float  # how many commands it takes, and a bit more if they aren't on a 32nd note
    volume: int  # where it starts
    swells: tuple[Swell, ...]


def write_swells(notes: list[PlacedNote]) -> list[PlacedNote]:
    """Write the changes of volume. Notes of an instrument have the same ones, if that doesn't take more commands."""
    by_instrument: dict[int, list[_Shared]] = {}
    for index, note in enumerate(notes):
        if note.loudness:
            _share(note.loudness, index, by_instrument.setdefault(note.instrument, []))
    out = list(notes)
    for shared in (shared for same in by_instrument.values() for shared in same):
        for index in shared.indexes:
            length = len(notes[index].loudness.path)
            swells = tuple(cut_swells(shared.written.swells, shared.written.volume, length))
            out[index] = replace(notes[index], volume=shared.written.volume, swells=swells)
    return out


def cut_swells(swells: Iterable[Swell], volume: int | None, length: int) -> Iterator[Swell]:
    """The swells of a note that is only so many ticks long. `volume` is how loud it starts."""
    for swell in swells:
        if swell.at >= length:
            return
        ticks = min(swell.ticks, length - swell.at)
        share = ticks / swell.ticks if swell.ticks else 1
        volume = round(volume + share * (swell.volume - volume))
        yield Swell(swell.at, ticks, volume)


def _share(loudness: Loudness, index: int, shared: list[_Shared]) -> None:
    """Add a note to the first others that it can have the same volumes as, or start with new ones."""
    written = _write(loudness)
    for i, (their_loudness, theirs, indexes) in enumerate(shared):
        both = their_loudness.both(loudness)
        if both:
            written_both = _write(both)
            if written_both.cost <= max(theirs.cost, written.cost) + SWELL_COST:
                shared[i] = _Shared(both, written_both, [*indexes, index])
                return
    shared.append(_Shared(loudness, written, [index]))


def _write(loudness: Loudness) -> Written:
    path, low, high = (tuple(values.round(2).tolist()) for values in loudness[:3])
    return _fewest_commands(path, low, high, loudness.ties)


@dataclass
class _Ways:
    """The best way so far to get to each volume just before each tick."""

    cost: np.ndarray  # by tick and level
    came_from: np.ndarray  # the tick and level before, and the ticks of the swell there (0 if it's set, -1 if it stays)

    def add(self, tick: int, level: int, cost: float, came_from: tuple[int, int, int]) -> None:
        if cost < self.cost[tick, level]:
            self.cost[tick, level] = cost
            self.came_from[tick, level] = came_from


@cache
def _fewest_commands(path: tuple[float, ...], low: tuple[float, ...], high: tuple[float, ...],
                     ties: frozenset[int]) -> Written:
    """Go through the ticks once, and keep only the best way to each volume."""
    end, loudest = len(path), max(high)
    levels = np.unique(np.append(np.round(loudest * 10 ** (-np.arange(0, FAINTEST + 10, LEVEL_STEP) / 40)), 0))
    off = OFF_COST * 40 * abs(np.log10(np.maximum(levels, 1) / np.maximum(np.array(path), 1)[:, None]))
    near = (np.array(low)[:, None] <= levels) & (levels <= np.array(high)[:, None])  # by tick and level
    near[np.arange(end), off.argmin(axis=1)] = True
    ways = _Ways(np.full((end + 1, len(levels)), math.inf), np.zeros((end + 1, len(levels), 3), int))
    ways.cost[0, near[0]] = off[0, near[0]]
    for tick in range(end):
        cost = ways.cost[tick]
        reached = np.flatnonzero(np.isfinite(cost))
        cheapest = int(reached[cost[reached].argmin()])
        command = 1 if tick in ties else 1 + TIE_COST + _off_grid(tick)
        for level in np.flatnonzero(near[tick]).tolist():
            here = PER_TICK * float(off[tick, level])
            ways.add(tick + 1, level, float(cost[level]) + here, (tick, level, -1))
            if tick:
                ways.add(tick + 1, level, float(cost[cheapest]) + command + float(off[tick, level]), (tick, cheapest, 0))
        for level in reached.tolist():
            if cost[level] <= cost[cheapest] + 1:
                _add_swells(ways, tick, level, float(cost[level]) + command + SWELL_COST, levels, near, off, low, high)
    return _followed_back(ways, levels)


def _add_swells(ways: _Ways, tick: int, level: int, cost: float, levels: np.ndarray, near: np.ndarray, off: np.ndarray,
                low: tuple[float, ...], high: tuple[float, ...]) -> None:
    """Go on with every swell that starts on a tick from some level and stays close enough."""
    longest = min(len(low) - tick, LONGEST_SLIDE)
    after = np.arange(1, longest + 1)
    # How much louder it can get on each tick, so that it's close enough on all of them until some tick
    least = np.maximum.accumulate((np.array(low[tick:tick + longest]) - levels[level]) / after)
    most = np.minimum.accumulate((np.array(high[tick:tick + longest]) - levels[level]) / after)
    lengths = after[(least <= most) & ((after % SIXTY_FOURTH == 0) | (after == longest)) & (after > 1)]
    for ticks in lengths.tolist():
        each = (levels - levels[level]) / ticks
        goals = near[tick + ticks - 1] & (least[ticks - 1] <= each) & (each <= most[ticks - 1]) & (each != 0)
        for goal in np.flatnonzero(goals).tolist():
            ways.add(tick + ticks, goal, cost + float(off[tick + ticks - 1, goal]), (tick, level, ticks))


def _followed_back(ways: _Ways, levels: np.ndarray) -> Written:
    """The cheapest way to the end."""
    tick, level = len(ways.cost) - 1, int(ways.cost[-1].argmin())
    cost, swells = float(ways.cost[-1].min()), []
    while tick:
        before, came_from, ticks = ways.came_from[tick, level].tolist()
        if ticks >= 0:
            swells.append(Swell(before, ticks, int(levels[level])))
        tick, level = before, came_from
    return Written(cost, int(levels[level]), tuple(swells[::-1]))


def _off_grid(tick: int) -> float:
    """What it costs extra to start a command on this tick: it's neater on a 32nd note, or at least on a 64th."""
    return 0.4 * (tick % THIRTY_SECOND > 0) + 0.4 * (tick % SIXTY_FOURTH > 0)
