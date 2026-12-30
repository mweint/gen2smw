"""Find the beat, and put the notes on it.

The game rounds every start and end to a video frame, and its clock drifts by up to a frame, so the same bar
comes out a little different each time. Times that are less than a frame apart are the same here. Anything
more is music, and stays.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.instrument import Played
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Sound
from gen2smw.score.notation import SIXTEENTH
from gen2smw.score.placed_note import PlacedNote

FRAME_SECONDS = vgm.FRAME / vgm.RATE
FASTEST, SLOWEST = 0.075, 0.160  # seconds per sixteenth: 200 and 94 BPM
BARS = 16, 24  # sixteenths per bar: 4/4 or 6/4
OFFSETS = 0, 6, 3, 9, 2, 10, 1, 5, 7, 11, 4, 8  # ticks after a sixteenth, plainest first
TRIPLET_OFFSETS = 0, 4, 8, 6, 3, 9, 2, 10, 1, 5, 7, 11  # the same in a triplet, where thirds are plain too
TOO_FAR = 1.0  # what it costs to move a note by more than a frame: enough to only do it if nothing else fits


class _Placement(NamedTuple):
    """Ticks for the first few notes of a channel."""

    cost: float  # seconds that the notes are moved, plus a frame for every offset that is plainer
    ticks: list[int]


def count_sixteenths(played: Played, seconds: float) -> int:
    """How many sixteenths the song has."""
    starts = _start_seconds([sound for sounds in played.values() for sound, _ in sounds])
    counts = range(math.ceil(seconds / SLOWEST), int(seconds / FASTEST) + 1)
    return min(counts, key=lambda count: _unevenness(starts, seconds / count))


def place_sounds(played: Played, tick: float) -> dict[int, list[int]]:
    """The ticks that the sounds of each channel start on."""
    delays = _usual_delays([sound for sounds in played.values() for sound, _ in sounds], tick * SIXTEENTH)
    starts = {channel: np.array([sound.start / vgm.RATE - delays[_drum(sound)] for sound, _ in sounds])
              for channel, sounds in played.items()}
    all_starts = np.concatenate([*starts.values()])
    return {channel: _place(channel_starts, all_starts, tick) for channel, channel_starts in starts.items()}


def bar_length(sixteenths: int, notes: list[PlacedNote]) -> int:
    """The length of a bar in ticks: the one at which the song repeats itself most."""
    fitting = [bar for bar in BARS if sixteenths % bar == 0]
    if not fitting:
        raise ValueError(f"the song is {sixteenths} sixteenths long, which isn't a whole number of 4/4 or 6/4 bars")
    return SIXTEENTH * max(fitting, key=lambda bar: _repeats(notes, bar))


def _start_seconds(sounds: list[Sound]) -> np.ndarray:
    return np.array([sound.start for sound in sounds]) / vgm.RATE


def _drum(sound: Sound) -> int | None:
    """Which drum it is, or None for a note."""
    return sound.drum if isinstance(sound, Hit) else None


def _off_beat(starts: np.ndarray, step: float) -> np.ndarray:
    """How far each start is from the nearest sixteenth, in sixteenths."""
    return starts / step - np.round(starts / step)


def _unevenness(starts: np.ndarray, step: float) -> float:
    """How much the notes vary in how far they are from the beat."""
    off = _off_beat(starts, step)
    return float(((off - np.median(off)) ** 2).mean())


def _usual_delays(sounds: list[Sound], step: float) -> dict[int | None, float]:
    """How long after the beat notes and each drum usually start, in seconds.

    Drums start a little sooner than notes. One may differ from the others by a frame; more is music.
    """
    by_drum: dict[int | None, list[Sound]] = {}
    for sound in sounds:
        by_drum.setdefault(_drum(sound), []).append(sound)
    delays = {drum: _usual_delay(same, step) for drum, same in by_drum.items()}
    hits = [sound for sound in sounds if isinstance(sound, Hit)]
    if hits:
        usual = _usual_delay(hits, step)
        for drum in delays.keys() - {None}:
            delays[drum] = min(max(delays[drum], usual - FRAME_SECONDS), usual + FRAME_SECONDS)
    return delays


def _usual_delay(sounds: list[Sound], step: float) -> float:
    return float(np.median(_off_beat(_start_seconds(sounds), step))) * step


def _place(starts: np.ndarray, all_starts: np.ndarray, tick: float) -> list[int]:
    """Put each note of a channel on the plainest tick within a frame, all at once.

    One by one, a hit just before the beat would take the beat from the next. `all_starts` is when the notes
    of all channels start: they show where the beat is around a note, and whether it's in a triplet.
    """
    thirds = _near_thirds(all_starts, tick)
    best = {-1: _Placement(0.0, [])}  # for each tick that the last note can be on
    for start in starts:
        offsets = TRIPLET_OFFSETS if _in_triplet(start, thirds, tick) else OFFSETS
        best = _place_next(best, start - _drift(start, all_starts, tick * SIXTEENTH), offsets, tick)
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


def _drift(start: float, all_starts: np.ndarray, step: float) -> float:
    """How far the notes around this one are from the beat, in seconds."""
    around = all_starts[abs(all_starts - start) <= max(BARS) * step]
    return np.median(_off_beat(around, step)) * step


def _near_thirds(starts: np.ndarray, tick: float) -> np.ndarray:
    """The starts that are within a tick of a third of a sixteenth, or of two."""
    offsets = starts / tick % SIXTEENTH
    return starts[(abs(offsets - 4) <= 1) | (abs(offsets - 8) <= 1)]


def _in_triplet(start: float, thirds: np.ndarray, tick: float) -> bool:
    """Whether a note is near a third of a sixteenth, and so is one that is about two thirds away."""
    apart = abs(thirds - start) / tick
    return start in thirds and bool(((apart > SIXTEENTH / 2) & (apart < SIXTEENTH)).any())


def _repeats(notes: list[PlacedNote], bar: int) -> int:
    """How many notes are played again a bar later."""
    known = {(note.channel, note.start // SIXTEENTH, note.instrument) for note in notes}
    return sum((note.channel, note.start // SIXTEENTH + bar, note.instrument) in known for note in notes)
