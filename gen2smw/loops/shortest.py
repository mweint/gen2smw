"""Write the steps of a song with as little to read as possible, once it's clear which phrases are labeled.

What counts is how much there is to read, not how many bytes it takes.

The search needs the same steps folded again and again, so the results are kept. What is inside [ ] loops is always
folded the same (`LoopBodies`). Everything else only changes where a label does (`LabeledSong.relabel`).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from functools import cache
from typing import NamedTuple

from gen2smw.loops.phrases import Phrases, Places
from gen2smw.loops.repeats import Repeat, find_repeats
from gen2smw.loops.song_steps import Phrase, SongSteps
from gen2smw.loops.steps import Loop, Parts, Step

# What it costs to read something, compared with a note
BRACKETS = 1  # of a loop
NUMBER = 0.5  # playing a phrase again
MOVE = 3  # and how much more that is if it's higher or lower
PART = 1  # and how much more that is for a part of a bar, times how much of the bar is missing
CUT_SHORT = 2  # and how much more that is if the rest of the bar is nearly always the same too


class _Folded(NamedTuple):
    """Some steps, folded so that there's the least to read."""

    cost: float  # to read
    parts: Parts
    played: tuple[Phrase, ...]  # the labeled phrases, once for each place
    played_in_double: tuple[Phrase, ...]  # the ones of those in a [[ ]] loop


_Known = dict[tuple[int, int, bool], _Folded]  # by the first step, the one after the last, and `allow_double`


class _LoopChoice(NamedTuple):
    """A loop that could go somewhere."""

    cost: float
    size: int  # steps in its body
    times: int
    is_double: bool  # [[ ]]
    body: _Folded
    phrase: Phrase | None = None  # which one it plays, if it's labeled
    moved: int = 0  # semitones

    @property
    def steps(self) -> int:
        """How many it plays."""
        return self.size * self.times


class _Ways(NamedTuple):
    """The best way to write everything from each step to the end."""

    costs: dict[int, float]
    loops: dict[int, _LoopChoice]  # what to start with; if there's none, the step is written out

    def cost_with(self, loop: _LoopChoice, place: int) -> float:
        """What it costs from a step to the end, if this loop comes first."""
        return loop.cost + self.costs[place + loop.steps]

    def best_loop(self, loops: Iterable[_LoopChoice], place: int) -> _LoopChoice | None:
        """The one to start with at some step. If several are as good, it's the one that plays the most steps."""
        return min(loops, key=lambda loop: (self.cost_with(loop, place), -loop.steps), default=None)


class LoopBodies:
    """What goes inside [ ] loops: steps and [[ ]] loops, but never a labeled phrase.

    That doesn't depend on what is labeled, so each body is only folded once.
    """

    def __init__(self, song: SongSteps) -> None:
        self.song = song
        self.folded = cache(self._folded)
        self._repeats = find_repeats(song)

    def _folded(self, start: int, end: int, *, allow_double: bool) -> _Folded:
        return _fold(self.song.steps, start, end, lambda place: self._loops(place, end) if allow_double else ())

    def _loops(self, place: int, end: int) -> Iterator[_LoopChoice]:
        for repeat in self.repeats_at(place, end):
            body = self.folded(place, place + repeat.size, allow_double=False)
            yield _unlabeled(repeat, body, is_double=True)

    def repeats_at(self, place: int, end: int) -> list[Repeat]:
        """What repeats right away from a step, as many times as there's room for."""
        return [Repeat(size, min(times, (end - place) // size)) for size, times in self._repeats[place]
                if place + 2 * size <= end]


class LabeledSong:
    """A song with some of its phrases labeled, written the shortest way."""

    def __init__(self, bodies: LoopBodies, phrases: Phrases, places: Places, known: _Known,
                 flat: frozenset[Phrase] = frozenset()) -> None:
        """`places` are the labeled phrases. `known` is what is folded already. `flat` phrases can't have a [[ ]]."""
        self.places = places
        self._bodies, self._phrases, self._known, self._flat = bodies, phrases, known, flat
        self._labeled_at: dict[int, list[Phrase]] = defaultdict(list)  # the phrases that start at each step
        for phrase, starts in places.items():
            for start in starts:
                self._labeled_at[start].append(phrase)
        self._number_costs = {phrase: number_cost(phrase, phrases) for phrase in places}
        self._channels = [self._folded(channel.start, channel.end, allow_double=True)
                          for channel in bodies.song.channels]
        self.cost = self._cost()

    def relabel(self, places: Places) -> LabeledSong:
        """The same song with other phrases labeled. Only what has a change in it is folded again."""
        either = places | self.places
        changed = sorted(start for phrase in places.keys() ^ self.places.keys() for start in either[phrase])
        unchanged = {(start, end, allow_double): folded for (start, end, allow_double), folded in self._known.items()
                     if bisect_left(changed, start) == bisect_left(changed, end)}
        return LabeledSong(self._bodies, self._phrases, places, unchanged)

    def played(self) -> list[Phrase]:
        """The labeled phrases, once for each place where they're played."""
        return [phrase for channel in self._channels for phrase in channel.played]

    def parts(self) -> list[Parts]:
        """The channels. A phrase that is played in a [[ ]] loop is written without one of its own."""
        flat = frozenset(phrase for channel in self._channels for phrase in channel.played_in_double)
        song = LabeledSong(self._bodies, self._phrases, self.places, {}, flat)
        return [channel.parts for channel in song._channels]

    def _cost(self) -> tuple[float, int]:
        """What it all costs to read. If two ways cost the same, the one with more phrases is better."""
        bodies = sum(self._bodies.folded(starts[0], starts[0] + len(phrase), allow_double=True).cost + BRACKETS
                     for phrase, starts in self.places.items())
        return sum(channel.cost for channel in self._channels) + bodies, -len(self.places)

    def _folded(self, start: int, end: int, *, allow_double: bool) -> _Folded:
        key = start, end, allow_double
        if key not in self._known:
            self._known[key] = _fold(
                self._bodies.song.steps, start, end, lambda place: self._loops(place, end, allow_double))
        return self._known[key]

    def _loops(self, place: int, end: int, allow_double: bool) -> Iterator[_LoopChoice]:
        """The loops that can start at a step. Only [[ ]] can have labeled phrases in them."""
        yield from self._labeled_loops(place, end)
        for repeat in self._bodies.repeats_at(place, end):
            body_end = place + repeat.size
            if allow_double:
                yield _unlabeled(repeat, self._folded(place, body_end, allow_double=False), is_double=True)
            body = self._bodies.folded(place, body_end, allow_double=allow_double)
            yield _unlabeled(repeat, body, is_double=False)

    def _labeled_loops(self, place: int, end: int) -> Iterator[_LoopChoice]:
        song = self._bodies.song
        for phrase in self._labeled_at.get(place, ()):
            moved = song.moved(phrase, place)
            written = next(start for start in self.places[phrase] if not song.moved(phrase, start)) if moved else place
            body = self._bodies.folded(written, written + len(phrase), allow_double=phrase not in self._flat)
            cost = self._number_costs[phrase] + (MOVE if moved else 0)
            for times in range(1, self._times_in_a_row(phrase, place, end) + 1):
                yield _LoopChoice(cost, len(phrase), times, is_double=False, body=body, phrase=phrase, moved=moved)

    def _times_in_a_row(self, phrase: Phrase, place: int, end: int) -> int:
        """How many times a phrase is played right away, each time as high as the first."""
        first, times = place, 0
        while place + len(phrase) <= end and self._bodies.song.ids[place:place + len(phrase)] == \
                self._bodies.song.ids[first:first + len(phrase)] and phrase in self._labeled_at.get(place, ()):
            times += 1
            place += len(phrase)
        return times


def number_cost(phrase: Phrase, phrases: Phrases) -> float:
    """What it costs to read that a phrase is played by its number."""
    return NUMBER + PART * phrases.missing.get(phrase, 0) + CUT_SHORT * (phrase in phrases.cut_short)


def _unlabeled(repeat: Repeat, body: _Folded, *, is_double: bool) -> _LoopChoice:
    return _LoopChoice(BRACKETS + body.cost, repeat.size, repeat.times, is_double, body)


def _fold(steps: tuple[Step, ...], start: int, end: int,
          loops_at: Callable[[int], Iterable[_LoopChoice]]) -> _Folded:
    """Fold the steps from `start` to `end` the best way. `loops_at` gives the loops that can start at a step."""
    after_loop, after_step = _best_ways(steps, start, end, loops_at)
    parts: list[Step | Loop] = []
    played: list[Phrase] = []
    played_in_double: list[Phrase] = []
    place, loop = start, after_loop.loops.get(start)
    while place < end:
        if loop is None:
            parts.append(steps[place])
            place += 1
            loop = after_step.loops.get(place)
        else:
            is_phrase = loop.phrase is not None
            parts.append(Loop(loop.body.parts, loop.times, loop.is_double, loop.moved, is_phrase))
            if is_phrase:
                played.append(loop.phrase)
            played += loop.body.played
            played_in_double += loop.body.played  # only a [[ ]] can have labeled phrases in it
            place += loop.steps
            loop = after_loop.loops.get(place)
    return _Folded(after_loop.costs[start], tuple(parts), tuple(played), tuple(played_in_double))


def _best_ways(steps: tuple[Step, ...], start: int, end: int,
               loops_at: Callable[[int], Iterable[_LoopChoice]]) -> tuple[_Ways, _Ways]:
    """The best ways to go on after a loop or at the start, and after a step, where a rest can cost less.

    It goes backwards, because what is best at a step depends on what comes after it.
    """
    after_loop, after_step = _Ways({end: 0}, {}), _Ways({end: 0}, {})
    for place in reversed(range(start, end)):
        rest = after_step.costs[place + 1]
        after_loop.costs[place] = steps[place].first_cost + rest
        after_step.costs[place] = steps[place].later_cost + rest
        loop = after_loop.best_loop(loops_at(place), place)
        if loop is not None:
            cost = after_loop.cost_with(loop, place)
            for ways in after_loop, after_step:
                if cost < ways.costs[place]:
                    ways.costs[place] = cost
                    ways.loops[place] = loop
    return after_loop, after_step
