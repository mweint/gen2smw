"""Find the drum hits in samples that a file doesn't store: it only has what the game wrote to the chip, one by one.

So it doesn't say where a hit starts. After a pause that's clear. If a drum cuts off another one, the place shows when the
same sound comes after something else in another part of the song.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from gen2smw.reading.mending import HEAD, SILENT_HEAD, UNHEARD_SAMPLES, is_heard
from gen2smw.reading.vgm import FRAME, RATE, UNHEARD, Run

STILL = round(0.05 * RATE)  # if the chip gets the same value for this long, the sound is over
REPEATS = 0.001  # the share of samples that are like the one before, if a file doesn't leave those out
SINGLES = 0.1  # at least this share of the writes come one sample after the last, even if a file leaves some out
BEFORE = 16  # how many samples before a sound show what it comes after
SHIFTS = range(-2, 3)  # samples; it's still the same if it's this much earlier or later
CHANGES = 32  # how many changes of the value it takes to recognize a sound; a power of two
LONGEST_KNOWN = 3  # samples; if repeats are left out, you can't tell exactly how long a value stays for longer
AGAIN = 2 * FRAME  # a sound that comes back sooner is only a wave that repeats
MIXER = 0x9E3779B97F4A7C15  # any big odd number


class _Piece(NamedTuple):
    """What the game writes from some time on."""

    times: np.ndarray
    values: np.ndarray

    def split(self, starts: Iterable[int]) -> list[_Piece]:
        return [self.part(start, end) for start, end in pairwise([0, *starts, len(self.times)])]

    def part(self, start: int, end: int) -> _Piece:
        return _Piece(self.times[start:end], self.values[start:end])


class _Place(NamedTuple):
    piece: int
    start: int  # in samples


def leaves_out_repeats(values: np.ndarray) -> bool:
    """Whether a file doesn't have what a game writes if that's the same as before."""
    return len(values) > 1 and (np.diff(values) == 0).mean() < REPEATS


def find_hits(times: np.ndarray, values: np.ndarray, has_gaps: bool) -> list[Run]:
    """The hits in what a game writes to a chip. `values` are from 0 to 255. `has_gaps` is if repeats are left out."""
    if len(values) < UNHEARD_SAMPLES:
        return []
    longest_pause = STILL if has_gaps else UNHEARD
    pieces = _Piece(times, values).split(np.flatnonzero(np.diff(times) > longest_pause) + 1)
    if has_gaps:
        pieces = [_with_repeats(piece) for piece in pieces]
    pieces = _joined(_heard(pieces))
    hits = _heard(hit for piece, starts in zip(pieces, _starts(pieces)) for hit in piece.split(starts))
    return [Run(None, hit.times.tolist(), bytearray(hit.values.astype(np.uint8).tobytes())) for hit in hits]


def _with_repeats(piece: _Piece) -> _Piece:
    """Put back the samples that a file leaves out because they're like the one before."""
    if len(piece.times) < UNHEARD_SAMPLES:
        return piece
    steps = np.diff(piece.times)
    counts = np.append(np.round(steps / _shortest(steps)).clip(1).astype(int), 1)
    since = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)  # the last write, in samples
    later = np.round(since * np.repeat(np.append(steps, 0) / counts, counts)).astype(int)
    return _Piece(np.repeat(piece.times, counts) + later, np.repeat(piece.values, counts))


def _shortest(steps: np.ndarray) -> float:
    """How long one sample takes, if some steps are longer because repeats are left out."""
    one = max(float(np.quantile(steps, SINGLES)), 1)
    while (mean := float(steps[steps < 1.5 * one].mean())) > one:
        one = mean
    return one


def _heard(pieces: Iterable[_Piece]) -> list[_Piece]:
    """The parts of some pieces that you can hear, from the first change of the value to the last."""
    parts = [piece.part(changes[0], changes[-1] + 1) for piece in pieces for changes in _changes(piece)]
    return [part for part in parts if is_heard(part.values)]


def _changes(piece: _Piece) -> Iterator[np.ndarray]:
    """Where the value changes, apart for each stretch between two silences."""
    changes = np.flatnonzero(np.diff(piece.values)) + 1
    if len(changes):
        yield from np.split(changes, np.flatnonzero(np.diff(piece.times[changes]) > STILL) + 1)


def _joined(pieces: list[_Piece]) -> list[_Piece]:
    """Join two pieces if there's only a pause between them, and another hit plays that part without one."""
    if not pieces:
        return []
    marks = _marks(np.concatenate([piece.values for piece in pieces]), 2 * HEAD)
    left = np.concatenate([np.arange(len(piece.values), 0, -1) for piece in pieces])[:len(marks)]
    known = set(marks[left >= 2 * HEAD].tolist())
    joined, place = pieces[:1], 0
    for before, piece in pairwise(pieces):
        place += len(before.times)
        around = place - HEAD
        if piece.times[0] - before.times[-1] <= STILL and 0 <= around < len(marks) and int(marks[around]) in known:
            joined[-1] = _Piece(*(np.append(*both) for both in zip(joined[-1], piece)))
        else:
            joined.append(piece)
    return joined


def _starts(pieces: list[_Piece]) -> list[list[int]]:
    """Where a hit cuts off the one before it, in each piece."""
    starts: list[list[int]] = [[] for _ in pieces]
    for places in _repeated_sounds(pieces):
        befores = [_before(pieces, place) for place in places]
        if any(_is_other_sound(befores[0], other) for other in befores[1:]):
            for piece, start in places:
                starts[piece].append(start)
    return [_far_apart(found) for found in starts]


def _repeated_sounds(pieces: list[_Piece]) -> Iterator[list[_Place]]:
    """The places where the same CHANGES come after a different one."""
    if not pieces:
        return
    changes = [np.append(0, np.flatnonzero(np.diff(piece.values)) + 1) for piece in pieces]  # by piece
    values = np.concatenate([piece.values[own] for piece, own in zip(pieces, changes)])
    times = np.concatenate([piece.times[own] for piece, own in zip(pieces, changes)])
    lasts = np.concatenate([np.diff(own, append=len(piece.values)) for piece, own in zip(pieces, changes)])
    numbers = np.repeat(np.arange(len(pieces)), [*map(len, changes)])  # of their pieces
    samples = np.concatenate(changes)
    stays = values * (LONGEST_KNOWN + 1) + lasts.clip(max=LONGEST_KNOWN)  # a value and how long
    marks = _marks(stays, CHANGES)
    places = np.flatnonzero(numbers[:len(marks)] == numbers[len(numbers) - len(marks):])
    places = places[np.argsort(marks[places], kind="stable")]
    is_same = np.append(False, np.diff(marks[places]) == 0)
    comes_again = is_same & np.append(False, (np.diff(numbers[places]) == 0) & (np.diff(times[places]) < AGAIN))
    # A sound can start with the value that the one before it ends with. Then that value only stays for longer.
    before = np.where(samples[places] == 0, -1, stays[places - 1])
    groups = [*np.flatnonzero(~is_same).tolist(), len(places)]
    differs = np.append(False, is_same[1:] & (np.diff(before) != 0))
    for number in np.unique(np.searchsorted(groups, np.flatnonzero(differs), "right") - 1).tolist():
        group = np.arange(groups[number], groups[number + 1])
        group = places[group[~comes_again[group]]]
        if np.ptp(values[group[0]:][:CHANGES]) >= SILENT_HEAD:
            yield [_Place(int(numbers[place]), int(samples[place])) for place in group]


def _before(pieces: list[_Piece], place: _Place) -> np.ndarray | None:
    """The samples before a place, or None if there's silence."""
    return pieces[place.piece].values[place.start - BEFORE:place.start] if place.start >= BEFORE else None


def _is_other_sound(one: np.ndarray | None, other: np.ndarray | None) -> bool:
    """Whether the samples before two places differ."""
    if one is None or other is None:
        return one is not other
    edge = max(SHIFTS)
    return not any(np.array_equal(one[edge:-edge], other[edge + shift:len(other) - edge + shift]) for shift in SHIFTS)


def _far_apart(starts: list[int]) -> list[int]:
    """The starts that don't come right after the last one."""
    kept = [0]
    for start in sorted(starts):
        if start - kept[-1] >= HEAD:
            kept.append(start)
    return kept[1:]


def _marks(row: np.ndarray, size: int) -> np.ndarray:
    """For each place in a row, a number that only the same `size` values have. `size` is a power of two."""
    marks = row.astype(np.uint64)
    factor, width = MIXER, 1
    while width < size and len(marks) > width:
        marks = marks[:-width] * np.uint64(factor) + marks[width:]
        factor, width = factor * factor % 2 ** 64, 2 * width
    return marks
