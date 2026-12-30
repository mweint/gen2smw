"""Find the drum hits in samples that a file doesn't store: it only has what the game wrote to the chip, one by one.

So it doesn't say where a hit starts. After a pause that's clear. If a drum cuts off another one, the place shows when the
same sound comes after something else in another part of the song.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from scipy.ndimage import uniform_filter1d

from gen2smw.reading.mending import HEAD, QUIETEST, SILENT_HEAD, UNHEARD_SAMPLES, is_heard
from gen2smw.reading.vgm import FRAME, RATE, UNHEARD, Run

STILL = round(0.05 * RATE)  # if the chip gets the same value for this long, the sound is over
REPEATS = 0.001  # the share of samples that are like the one before, if a file doesn't leave those out
BEFORE = 16  # so many changes are enough to recognize what a sound comes after
CHANGES = 32  # how many changes of the value it takes to recognize a sound; a power of two
ABOUT = 2.2  # times as long; a value stays for about as long in each hit, since the game isn't always on time
MOST = 0.87  # share of the changes that have to be alike, since the game sometimes plays nothing for a moment
SHIFTS = sorted(range(-8, 9), key=abs)  # how many changes later or earlier a hit can be than another one
SHORTEST = UNHEARD * HEAD // UNHEARD_SAMPLES  # if a hit starts so soon after the last one, that's the same start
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


class _Copy(NamedTuple):
    """A hit of the same drum as a longer one."""

    hit: int
    places: np.ndarray  # which value of the longer one each of its values is


class _Place(NamedTuple):
    piece: int
    start: int  # in changes of the value


def leaves_out_repeats(values: np.ndarray) -> bool:
    """Whether a file doesn't have what a game writes if that's the same as before."""
    return len(values) > 1 and (np.diff(values) == 0).mean() < REPEATS


def find_hits(times: np.ndarray, values: np.ndarray, has_gaps: bool) -> list[Run]:
    """The hits in what a game writes to a chip. `values` are from 0 to 255. `has_gaps` is if repeats are left out."""
    if len(values) < UNHEARD_SAMPLES:
        return []
    longest_pause = STILL if has_gaps else UNHEARD
    pieces = _joined(_heard(_Piece(times, values).split(np.flatnonzero(np.diff(times) > longest_pause) + 1)))
    hits = _heard(hit for piece, starts in zip(pieces, _starts(pieces)) for hit in piece.split(starts))
    if has_gaps:
        hits = _with_repeats(hits)
    return [Run(None, hit.times.tolist(), bytearray(hit.values.astype(np.uint8).tobytes())) for hit in hits
            if is_heard(hit.values)]


def _with_repeats(hits: list[_Piece]) -> list[_Piece]:
    """Put back the samples that a file leaves out because they're like the one before.

    Only the time shows how many those are, and the game isn't always on time. So all hits of a drum decide together.
    """
    filled = list(hits)
    for copies in _copies(hits):
        longest = np.diff(hits[copies[0].hit].times)
        lasts, paces = np.full((len(copies), len(longest)), np.nan), []  # a pace is how much slower a hit is
        for row, (number, places) in zip(lasts, copies):
            own = np.diff(hits[number].times)
            on_time = _are_alike(own, longest[places])
            paces.append(own[on_time].sum() / longest[places][on_time].sum())
            row[places] = own / paces[-1]
        usual = np.nanmedian(lasts, axis=0)
        one = _one_sample(usual)
        counts = np.round(usual / one).clip(1).astype(int)
        for (number, places), pace in zip(copies, paces):
            filled[number] = _filled(hits[number], counts[places], one * pace)
    return filled


def _filled(hit: _Piece, counts: np.ndarray, one: float) -> _Piece:
    """The hit with each value so many times, but the last one only once. `one` is how long a sample takes.

    If a value stays for longer than its samples take, the game made a pause.
    """
    steps = np.append(np.diff(hit.times), 0)
    # If the file lacks a value, the counts after that are for other ones, which can be a lot longer.
    counts = np.minimum(np.append(counts, 1), np.round(ABOUT * steps / one)).clip(1).astype(int)
    since = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)  # the last change, in samples
    later = np.round(since * np.repeat(np.minimum(steps / counts, one), counts)).astype(int)
    return _Piece(np.repeat(hit.times, counts) + later, np.repeat(hit.values, counts))


def _copies(hits: list[_Piece]) -> list[list[_Copy]]:
    """The hits of each drum, with the longest one first."""
    drums: list[list[_Copy]] = []
    for number in sorted(range(len(hits)), key=lambda number: len(hits[number].times), reverse=True):
        for copies in drums:
            places = _places_in(hits[copies[0].hit], hits[number])
            if places is not None:
                copies.append(_Copy(number, places))
                break
        else:
            drums.append([_Copy(number, np.arange(len(hits[number].times) - 1))])
    return drums


def _places_in(known: _Piece, hit: _Piece) -> np.ndarray | None:
    """Which value of a known hit each one of another hit is, if it's the same drum.

    A few can be missing in either of them. So each part goes where most of the values around it fit.
    """
    lasts, known_lasts = np.diff(hit.times), np.diff(known.times)
    places = np.arange(len(lasts)) + np.array(SHIFTS)[:, None]
    is_inside = (places >= 0) & (places < len(known_lasts))
    places = places.clip(0, len(known_lasts) - 1)
    fits = is_inside & (hit.values[:-1] == known.values[places]) & _are_alike(lasts, known_lasts[places])
    best = uniform_filter1d(fits.astype(float), BEFORE, axis=1).argmax(0), np.arange(len(lasts))
    return places[best] if fits[best].mean() >= MOST else None


def _are_alike(lasts: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Whether some values stay for about as long as others, in log steps."""
    return np.maximum(lasts, others) <= ABOUT * np.minimum(lasts, others) + 1


def _one_sample(steps: np.ndarray) -> float:
    """How long one sample takes, if some steps are longer because repeats are left out. Most come right after."""
    usual = 1 + np.bincount(np.round(steps).astype(int))[1:].argmax()
    return float(steps[abs(steps - usual) < usual / 2].mean())


def _heard(pieces: Iterable[_Piece]) -> list[_Piece]:
    """The parts of some pieces that you can hear, from the first change of the value to the last."""
    parts = [piece.part(changes[0], changes[-1] + 1) for piece in pieces for changes in _changes(piece)]
    return [part for part in parts if part.times[-1] - part.times[0] >= UNHEARD and np.ptp(part.values) >= QUIETEST]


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
    changes = [np.append(0, np.flatnonzero(np.diff(piece.values)) + 1) for piece in pieces]
    starts: list[list[int]] = [[] for _ in pieces]
    for places in _repeated_sounds([_Piece(piece.times[own], piece.values[own]) for piece, own in zip(pieces, changes)]):
        for place in places:
            starts[place.piece].append(int(changes[place.piece][place.start]))
    return [_far_apart(found, piece.times) for found, piece in zip(starts, pieces)]


def _repeated_sounds(pieces: list[_Piece]) -> Iterator[list[_Place]]:
    """The places where the same CHANGES come after a different sound. The pieces only have the changes of the value."""
    sizes = [len(piece.times) for piece in pieces]
    if sum(sizes) < CHANGES:
        return
    values, times = (np.concatenate(both) for both in zip(*((piece.values, piece.times) for piece in pieces)))
    numbers = np.repeat(np.arange(len(pieces)), sizes)  # of their pieces
    starts = np.arange(len(values)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    marks = _marks(values, CHANGES)
    places = np.flatnonzero(numbers[:len(marks)] == numbers[len(numbers) - len(marks):])
    places = places[np.argsort(marks[places], kind="stable")]
    before = np.where(starts == 0, -1, np.roll(values, 1))
    for group in np.split(places, np.flatnonzero(np.diff(marks[places])) + 1):
        if np.ptp(values[group[0]:][:CHANGES]) < SILENT_HEAD:
            continue
        while len(group) and np.ptp(before[group]):
            lasts = np.diff(times[group[:, None] + np.arange(CHANGES)])
            is_alike = _are_alike(lasts, lasts[0]).mean(1) >= MOST
            alike, group = group[is_alike], group[~is_alike]
            comes_again = (np.diff(numbers[alike]) == 0) & (np.diff(times[alike]) < AGAIN)
            alike = alike[np.append(True, ~comes_again)]
            found = [_Place(int(numbers[place]), int(starts[place])) for place in alike]
            if np.ptp(before[alike]) and any(_is_other_sound(pieces, found[0], other) for other in found[1:]):
                yield found


def _is_other_sound(pieces: list[_Piece], one: _Place, other: _Place) -> bool:
    """Whether something else comes before two places.

    If a few samples of a drum are missing, it's still the same drum before them. One that is missing can't be in both
    of the parts that are compared.
    """
    if (one.start < BEFORE) != (other.start < BEFORE):
        return True  # there's silence before one of them
    if one.start < BEFORE:
        return False
    before, other_before = (pieces[place.piece].part(max(place.start - 4 * BEFORE, 0), place.start).values
                            .astype(np.uint8) for place in (one, other))
    parts = [before[-BEFORE:], before[-2 * BEFORE:-BEFORE]]
    return not any(len(part) == BEFORE and part.tobytes() in other_before.tobytes() for part in parts)


def _far_apart(starts: list[int], times: np.ndarray) -> list[int]:
    """The starts that don't come right after the last one."""
    kept = [0]
    for start in sorted(starts):
        if times[start] - times[kept[-1]] >= SHORTEST:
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
