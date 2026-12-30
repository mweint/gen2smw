"""Put the notes on the beat.

The game rounds every start and end to a video frame, and its clock drifts by up to a frame, so the same bar
comes out a little different each time. Times that are less than a frame apart are the same here. Anything
more is music, and stays. Where the game doesn't keep to a tempo there's no beat to look for, so the notes only
go to the closest place.

All times here are in the game's frames.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from itertools import accumulate
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.instrument import Played
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Sound, is_struck
from gen2smw.score.notation import SIXTEENTH, THIRTY_SECOND
from gen2smw.score.tempo import are_in_tempo

AROUND = 24 * SIXTEENTH  # how many ticks before and after a note show where the beat is
OFFSETS = 0, 6, 3, 9, 2, 10, 1, 5, 7, 11, 4, 8  # ticks after a sixteenth, plainest first
TRIPLET_OFFSETS = 0, 4, 8, 6, 3, 9, 2, 10, 1, 5, 7, 11  # the same in a triplet, where thirds are plain too
TRIPLETS = 8, 16, 32  # ticks per sixteenth, eighth and quarter of one
TRIPLET_GROUPS = (8, 3), (16, 3), (16, 6)  # ticks per note, and how many are looked at together
TOO_FAR = 60.0  # what it costs to move a note by more than a frame: enough to only do it if nothing else fits


class _Placement(NamedTuple):
    """Ticks for the first few notes of a channel."""

    cost: float  # frames that the notes are moved, and one more for every offset that is plainer
    ticks: list[int]


class _Beat(NamedTuple):
    """What shows where the beat is around a note, and whether it's in a triplet."""

    tick: float
    grid: float  # how far apart the notes usually are: sixteenths, or 32nds if many of those are used
    starts: np.ndarray  # when all notes start
    in_tempo: np.ndarray  # when those start that are in the tempo


def place_sounds(played: Played, tick: float, frame: int, limits: dict[int, float],
                 has_beat: bool = True) -> dict[int, list[int]]:
    """The ticks that the sounds of each channel start on. A frame is so many log steps.

    Only a beat shows how late the notes and each drum usually are, so without one they stay where they are. `limits` has the tick that a channel's sounds have to come before, if there's anything after them.
    """
    sounds = [sound for same_channel in played.values() for sound, _ in same_channel if is_struck(sound)]
    fits = _are_in_tempo(sounds, tick, frame)
    in_tempo = [sound for sound, is_in_tempo in zip(sounds, fits) if is_in_tempo and has_beat]
    grid = _grid(_starts(in_tempo, frame), tick)
    delays = _usual_delays(in_tempo, grid, frame)

    def on_time(some: list[Sound]) -> np.ndarray:
        return np.array([sound.start / frame - delays.get(_drum(sound), 0.0) for sound in some])

    beat = _Beat(tick, grid, on_time(sounds), on_time(in_tempo))
    return {channel: _place(on_time([sound for sound, _ in same_channel]), beat, limits.get(channel, math.inf))
            for channel, same_channel in played.items()}


def _starts(sounds: list[Sound], frame: int) -> np.ndarray:
    return np.array([sound.start for sound in sounds]) / frame


def _are_in_tempo(sounds: list[Sound], tick: float, frame: int) -> np.ndarray:
    """Whether each sound is in a part of the song that keeps to the tempo."""
    starts = _starts(sounds, frame)
    order = starts.argsort()
    fits = np.empty(len(sounds), bool)
    fits[order] = are_in_tempo(starts[order], tick * SIXTEENTH)
    return fits


def _drum(sound: Sound) -> int | None:
    """Which drum it is, or None for a note."""
    return sound.drum if isinstance(sound, Hit) else None


def _grid(starts: np.ndarray, tick: float) -> float:
    """How far apart the places are that show where the beat is: sixteenths, or 32nds if many are used."""
    return tick * max((SIXTEENTH, THIRTY_SECOND), key=lambda length: _evenness(starts, tick * length))


def _evenness(starts: np.ndarray, step: float) -> float:
    """1 if all notes are equally late after a multiple of the step, 0 if they are anywhere."""
    return float(abs(np.exp(2j * np.pi * starts / step).mean())) if len(starts) else 0.0


def _off_grid(starts: np.ndarray, grid: float) -> np.ndarray:
    """How far each start is from the nearest place on the grid, in grid steps."""
    return starts / grid - np.round(starts / grid)


def _usual_delays(sounds: list[Sound], grid: float, frame: int) -> dict[int | None, float]:
    """How long after the beat notes and each drum usually start.

    Drums start a little sooner than notes. One may differ from the others by a frame; more is music.
    """
    by_drum: dict[int | None, list[Sound]] = {}
    for sound in sounds:
        by_drum.setdefault(_drum(sound), []).append(sound)
    delays = {drum: _usual_delay(same, grid, frame) for drum, same in by_drum.items()}
    hits = [sound for sound in sounds if isinstance(sound, Hit)]
    if hits:
        usual = _usual_delay(hits, grid, frame)
        for drum in delays.keys() - {None}:
            delays[drum] = min(max(delays[drum], usual - 1), usual + 1)
    return delays


def _usual_delay(sounds: list[Sound], grid: float, frame: int) -> float:
    return float(np.median(_off_grid(_starts(sounds, frame), grid))) * grid


def _place(starts: np.ndarray, beat: _Beat, limit: float) -> list[int]:
    """Put each note of a channel on the plainest tick within a frame, all at once, and before the `limit`.

    One by one, a hit just before the beat would take the beat from the next.
    """
    tick = beat.tick
    thirds = _near_thirds(beat.starts, tick)
    on_time = starts - np.array([_drift(start, beat) for start in starts])
    best = {-1: _Placement(0.0, [])}  # for each tick that the last note can be on
    for start, moved, is_in_triplets in zip(starts, on_time, _in_triplets(on_time, tick)):
        offsets = TRIPLET_OFFSETS if is_in_triplets or _in_triplet(start, thirds, tick) else OFFSETS
        best = _place_next(best, moved, offsets, tick, limit)
    return min(best.values()).ticks


def _place_next(best: dict[int, _Placement], start: float, offsets: tuple[int, ...], tick: float,
                limit: float) -> dict[int, _Placement]:
    """Add a note to the best placement before each tick that it can be on."""
    placements = {}
    lasts = sorted(best)
    best_up_to = [*accumulate((best[last] for last in lasts), min)]
    sixteenth = int(start / (tick * SIXTEENTH))
    for rank, offset in enumerate(offsets):
        for near in (sixteenth - 1, sixteenth, sixteenth + 1):
            at = max(near, 0) * SIXTEENTH + offset
            earlier = bisect_left(lasts, at)
            if earlier and at < limit:
                before = best_up_to[earlier - 1]
                miss = abs(start - at * tick)
                cost = before.cost + miss + rank + TOO_FAR * (miss > 1)
                placements[at] = _Placement(cost, [*before.ticks, at])
    return placements


def _drift(start: float, beat: _Beat) -> float:
    """How late the notes are that start around this one, if there's a beat there."""
    near = beat.in_tempo[abs(beat.in_tempo - start) <= AROUND * beat.tick]
    return np.median(_off_grid(near, beat.grid)) * beat.grid if len(near) else 0.0


def _in_triplets(starts: np.ndarray, tick: float) -> np.ndarray:
    """Which notes of a channel are in an eighth, a quarter or a half that is all triplets."""
    found = np.zeros(len(starts), bool)
    for length, count in TRIPLET_GROUPS:
        group = np.round(starts / (length * tick)) // count
        for number in np.unique(group):
            found |= (group == number) & _are_triplets(starts[group == number], length, tick)
    return found


def _are_triplets(starts: np.ndarray, length: int, tick: float) -> bool:
    """Whether at least two of these notes are off the sixteenths, and all are closer to triplets than to 32nds."""
    places = np.round(starts / (length * tick)) * length
    misses = abs(starts - places * tick)
    misses_of_32nds = abs(_off_grid(starts, THIRTY_SECOND * tick)) * THIRTY_SECOND * tick
    has_thirds = np.count_nonzero(places % SIXTEENTH) >= 2
    return bool(has_thirds and misses.max() <= 1 and misses.sum() < misses_of_32nds.sum())


def _near_thirds(starts: np.ndarray, tick: float) -> np.ndarray:
    """The starts that are within a tick of a third of a sixteenth, or of two."""
    offsets = starts / tick % SIXTEENTH
    return starts[(abs(offsets - 4) <= 1) | (abs(offsets - 8) <= 1)]


def _in_triplet(start: float, thirds: np.ndarray, tick: float) -> bool:
    """Whether a note is near a third of a sixteenth, and so is one that a triplet has next to it."""
    apart = abs(thirds - start) / tick
    return start in thirds and any((abs(apart - length) < 2).any() for length in TRIPLETS)
