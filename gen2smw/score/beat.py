"""Put the notes on the beat.

The game rounds every start and end to a video frame, and its clock drifts by up to a frame, so the same bar
comes out a little different each time. Times that are less than a frame apart are the same here. Anything
more is music, and stays.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from gen2smw.instruments.instrument import Played
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Sound, is_struck
from gen2smw.score.notation import SIXTEENTH, THIRTY_SECOND

FRAME_SECONDS = vgm.FRAME / vgm.RATE
AROUND = 24 * SIXTEENTH  # how many ticks before and after a note show where the beat is
OFFSETS = 0, 6, 3, 9, 2, 10, 1, 5, 7, 11, 4, 8  # ticks after a sixteenth, plainest first
TRIPLET_OFFSETS = 0, 4, 8, 6, 3, 9, 2, 10, 1, 5, 7, 11  # the same in a triplet, where thirds are plain too
TRIPLETS = 8, 16, 32  # ticks per sixteenth, eighth and quarter of one
TRIPLET_GROUPS = (8, 3), (16, 3), (16, 6)  # ticks per note, and how many are looked at together
TOO_FAR = 1.0  # what it costs to move a note by more than a frame: enough to only do it if nothing else fits


class _Placement(NamedTuple):
    """Ticks for the first few notes of a channel."""

    cost: float  # seconds that the notes are moved, plus a frame for every offset that is plainer
    ticks: list[int]


def place_sounds(played: Played, tick: float) -> dict[int, list[int]]:
    """The ticks that the sounds of each channel start on."""
    sounds = [sound for same_channel in played.values() for sound, _ in same_channel if is_struck(sound)]
    grid = _grid(_start_seconds(sounds), tick)
    delays = _usual_delays(sounds, grid)
    delay_of = {sound: delays.get(_drum(sound), 0.0) for same_channel in played.values() for sound, _ in same_channel}
    starts = {channel: np.array([sound.start / vgm.RATE - delay_of[sound] for sound, _ in same_channel])
              for channel, same_channel in played.items()}
    all_starts = np.array([sound.start / vgm.RATE - delay_of[sound] for sound in sounds])
    return {channel: _place(channel_starts, all_starts, tick, grid) for channel, channel_starts in starts.items()}


def _start_seconds(sounds: list[Sound]) -> np.ndarray:
    return np.array([sound.start for sound in sounds]) / vgm.RATE


def _drum(sound: Sound) -> int | None:
    """Which drum it is, or None for a note."""
    return sound.drum if isinstance(sound, Hit) else None


def _grid(starts: np.ndarray, tick: float) -> float:
    """How far apart the places are that show where the beat is, in seconds: sixteenths, or 32nds if many are used."""
    return tick * max((SIXTEENTH, THIRTY_SECOND), key=lambda length: _evenness(starts, tick * length))


def _evenness(starts: np.ndarray, step: float) -> float:
    """1 if all notes are equally late after a multiple of the step, 0 if they are anywhere."""
    return float(abs(np.exp(2j * np.pi * starts / step).mean()))


def _off_grid(starts: np.ndarray, grid: float) -> np.ndarray:
    """How far each start is from the nearest place on the grid, in grid steps."""
    return starts / grid - np.round(starts / grid)


def _usual_delays(sounds: list[Sound], grid: float) -> dict[int | None, float]:
    """How long after the beat notes and each drum usually start, in seconds.

    Drums start a little sooner than notes. One may differ from the others by a frame; more is music.
    """
    by_drum: dict[int | None, list[Sound]] = {}
    for sound in sounds:
        by_drum.setdefault(_drum(sound), []).append(sound)
    delays = {drum: _usual_delay(same, grid) for drum, same in by_drum.items()}
    hits = [sound for sound in sounds if isinstance(sound, Hit)]
    if hits:
        usual = _usual_delay(hits, grid)
        for drum in delays.keys() - {None}:
            delays[drum] = min(max(delays[drum], usual - FRAME_SECONDS), usual + FRAME_SECONDS)
    return delays


def _usual_delay(sounds: list[Sound], grid: float) -> float:
    return float(np.median(_off_grid(_start_seconds(sounds), grid))) * grid


def _place(starts: np.ndarray, all_starts: np.ndarray, tick: float, grid: float) -> list[int]:
    """Put each note of a channel on the plainest tick within a frame, all at once.

    One by one, a hit just before the beat would take the beat from the next. `all_starts` is when the notes
    of all channels start: they show where the beat is around a note, and whether it's in a triplet.
    """
    thirds = _near_thirds(all_starts, tick)
    on_time = starts - np.array([_drift(start, all_starts, AROUND * tick, grid) for start in starts])
    best = {-1: _Placement(0.0, [])}  # for each tick that the last note can be on
    for start, moved, is_in_triplets in zip(starts, on_time, _in_triplets(on_time, tick)):
        offsets = TRIPLET_OFFSETS if is_in_triplets or _in_triplet(start, thirds, tick) else OFFSETS
        best = _place_next(best, moved, offsets, tick)
    return min(best.values()).ticks


def _place_next(best: dict[int, _Placement], start: float, offsets: tuple[int, ...],
                tick: float) -> dict[int, _Placement]:
    """Add a note to the best placement before each tick that it can be on."""
    placements = {}
    sixteenth = int(start / (tick * SIXTEENTH))
    for rank, offset in enumerate(offsets):
        for near in (sixteenth - 1, sixteenth, sixteenth + 1):
            at = max(near, 0) * SIXTEENTH + offset
            before = min((placement for last, placement in best.items() if last < at), default=None)
            if before is not None:
                miss = abs(start - at * tick)
                cost = before.cost + miss + rank * FRAME_SECONDS + TOO_FAR * (miss > FRAME_SECONDS)
                placements[at] = _Placement(cost, [*before.ticks, at])
    return placements


def _drift(start: float, all_starts: np.ndarray, around: float, grid: float) -> float:
    """How late the notes are that start within so many seconds of this one."""
    near = all_starts[abs(all_starts - start) <= around]
    return np.median(_off_grid(near, grid)) * grid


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
    return bool(has_thirds and misses.max() <= FRAME_SECONDS and misses.sum() < misses_of_32nds.sum())


def _near_thirds(starts: np.ndarray, tick: float) -> np.ndarray:
    """The starts that are within a tick of a third of a sixteenth, or of two."""
    offsets = starts / tick % SIXTEENTH
    return starts[(abs(offsets - 4) <= 1) | (abs(offsets - 8) <= 1)]


def _in_triplet(start: float, thirds: np.ndarray, tick: float) -> bool:
    """Whether a note is near a third of a sixteenth, and so is one that a triplet has next to it."""
    apart = abs(thirds - start) / tick
    return start in thirds and any((abs(apart - length) < 2).any() for length in TRIPLETS)
