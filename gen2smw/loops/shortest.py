"""Write the steps of a song with as little to read as possible, once it's clear which phrases are labeled.

What counts is how much there is to read, not how many bytes it takes.

The search needs the same steps folded again and again, so the results are kept. What is inside [ ] loops is always
folded the same (`LoopBodies`). Everything else only changes where a label does (`LabeledSong.relabel`).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator
from functools import cache
from itertools import accumulate
from operator import itemgetter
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


_LoopsAt = Callable[[int], Iterable[_LoopChoice]]  # the loops that can start at a step


class LoopBodies:
    """What goes inside [ ] loops: steps and [[ ]] loops, but never a labeled phrase.

    That doesn't depend on what is labeled, so each body is only folded once, and each [ ] loop only made once.
    """

    def __init__(self, song: SongSteps) -> None:
        self.song = song
        self.folded = cache(self._folded)
        self.repeated = cache(self._repeated)
        self.labeled = cache(self._labeled)
        self._repeats = find_repeats(song)
        self.places = [place for place, repeats in enumerate(self._repeats) if repeats]  # where a loop can start

    def _folded(self, start: int, end: int, *, allow_double: bool) -> _Folded:
        places = _between(self.places, start, end) if allow_double else []
        return _fold(self.song, start, end, places, lambda place: self._loops(place, end))

    def _loops(self, place: int, end: int) -> Iterator[_LoopChoice]:
        for repeat in self.repeats_at(place, end):
            body = self.folded(place, place + repeat.size, allow_double=False)
            yield _unlabeled(repeat, body, is_double=True)

    def repeats_at(self, place: int, end: int) -> list[Repeat]:
        """What repeats right away from a step, as many times as there's room for."""
        return [Repeat(size, min(times, (end - place) // size)) for size, times in self._repeats[place]
                if place + 2 * size <= end]

    def _repeated(self, place: int, end: int, allow_double: bool) -> list[tuple[Repeat, _LoopChoice]]:
        """What repeats right away from a step, each with its loop without a label."""
        return [(repeat, _unlabeled(repeat, self.folded(place, place + repeat.size, allow_double=allow_double), is_double=False))
                for repeat in self.repeats_at(place, end)]

    def _labeled(self, phrase: Phrase, starts: tuple[int, ...], cost: float,
                 allow_double: bool) -> dict[int, list[_LoopChoice]]:
        """The loops with a labeled phrase by where they start: one that plays it once, one that plays it twice, etc.

        `starts` are its places, and `cost` is that of its number.
        """
        moved = {start: self.song.moved(phrase, start) for start in starts}
        loops = {}
        for start in starts:
            written = next(place for place in starts if not moved[place]) if moved[start] else start
            body = self.folded(written, written + len(phrase), allow_double=allow_double)
            loops[start] = [_LoopChoice(cost + (MOVE if moved[start] else 0), len(phrase), times, is_double=False,
                                        body=body, phrase=phrase, moved=moved[start])
                            for times in range(1, self._times_in_a_row(phrase, start, moved.keys()) + 1)]
        return loops

    def _times_in_a_row(self, phrase: Phrase, place: int, starts: Collection[int]) -> int:
        """How many times a phrase is played right away, each time as high as the first."""
        ids, first, times = self.song.ids, place, 0
        while place in starts and ids[place:place + len(phrase)] == ids[first:first + len(phrase)]:
            times += 1
            place += len(phrase)
        return times


class LabeledSong:
    """A song with some of its phrases labeled, written the shortest way."""

    def __init__(self, bodies: LoopBodies, phrases: Phrases, places: Places, known: _Known,
                 flat: frozenset[Phrase] = frozenset()) -> None:
        """`places` are the labeled phrases. `known` is what is folded already. `flat` phrases can't have a [[ ]]."""
        self.places = places
        self._bodies, self._phrases, self._known = bodies, phrases, known
        self._labeled_at: dict[int, list[list[_LoopChoice]]] = defaultdict(list)  # for each phrase that starts at a step
        for phrase, starts in places.items():
            loops_at = bodies.labeled(phrase, tuple(starts), number_cost(phrase, phrases), phrase not in flat)
            for start, loops in loops_at.items():
                self._labeled_at[start].append(loops)
        self._loop_places = sorted({*bodies.places, *self._labeled_at})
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
            self._known[key] = _fold(self._bodies.song, start, end, _between(self._loop_places, start, end),
                                     lambda place: self._loops(place, end, allow_double))
        return self._known[key]

    def _loops(self, place: int, end: int, allow_double: bool) -> Iterator[_LoopChoice]:
        """The loops that can start at a step. Only [[ ]] can have labeled phrases in them."""
        for loops in self._labeled_at.get(place, ()):
            yield from loops[:(end - place) // loops[0].size]
        for repeat, loop in self._bodies.repeated(place, end, allow_double):
            if allow_double:
                yield _unlabeled(repeat, self._folded(place, place + repeat.size, allow_double=False), is_double=True)
            yield loop


def number_cost(phrase: Phrase, phrases: Phrases) -> float:
    """What it costs to read that a phrase is played by its number."""
    return NUMBER + PART * phrases.missing.get(phrase, 0) + CUT_SHORT * (phrase in phrases.cut_short)


def _unlabeled(repeat: Repeat, body: _Folded, *, is_double: bool) -> _LoopChoice:
    return _LoopChoice(BRACKETS + body.cost, repeat.size, repeat.times, is_double, body)


def _between(places: list[int], start: int, end: int) -> list[int]:
    """The ones from `start` up to `end`, if they're in order."""
    return places[bisect_left(places, start):bisect_left(places, end)]


def _fold(song: SongSteps, start: int, end: int, places: list[int], loops_at: _LoopsAt) -> _Folded:
    """Fold the steps from `start` to `end` the best way. Loops can only start at these places, which are in order."""
    cost, after_loop, after_step = _best_ways(song, start, end, places, loops_at)
    looped = sorted(after_step)
    parts: list[Step | Loop] = []
    played: list[Phrase] = []
    played_in_double: list[Phrase] = []
    place, loop = start, after_loop.get(start)
    while place < end:
        if loop is None:
            until = next(iter(looped[bisect_right(looped, place):]), end)
            parts += song.steps[place:until]
            place = until
            loop = after_step.get(place)
        else:
            is_phrase = loop.phrase is not None
            parts.append(Loop(loop.body.parts, loop.times, loop.is_double, loop.moved, is_phrase))
            if is_phrase:
                played.append(loop.phrase)
            played += loop.body.played
            played_in_double += loop.body.played  # only a [[ ]] can have labeled phrases in it
            place += loop.steps
            loop = after_loop.get(place)
    return _Folded(cost, tuple(parts), tuple(played), tuple(played_in_double))


def _best_ways(song: SongSteps, start: int, end: int, places: list[int],
               loops_at: _LoopsAt) -> tuple[float, dict[int, _LoopChoice], dict[int, _LoopChoice]]:
    """What the best way costs, and the loops that it can have at each place: after a loop or at the start, and after
    a step, where a rest can cost less. Without a loop there, the step is written out.

    It goes backwards, because what is best at a step depends on what comes after it.
    """
    costs = [0.0]  # up to the end from each step on, last to first, if there's a step before it
    with_loop: dict[int, float] = {}  # the same from the places where a loop is best, if there's another before it
    after_loop: dict[int, _LoopChoice] = {}
    after_step: dict[int, _LoopChoice] = {}

    def add_steps(first: int) -> None:
        """Add the costs of what is written out from this step on."""
        costs.extend(accumulate(reversed(song.later_costs[first:end + 1 - len(costs)]), initial=costs.pop()))

    def cost_after_loop(place: int) -> float:
        if place in with_loop or place == end:
            return with_loop.get(place, 0.0)
        return song.steps[place].first_cost + costs[end - place - 1]

    for place in reversed(places):
        add_steps(place)
        best = min(((loop.cost + cost_after_loop(place + loop.steps), -loop.steps, loop) for loop in loops_at(place)),
                   key=itemgetter(0, 1), default=None)
        if best is None:
            continue
        cost, _, loop = best
        if cost < cost_after_loop(place):
            with_loop[place], after_loop[place] = cost, loop
        if cost < costs[-1]:
            costs[-1], after_step[place] = cost, loop
    add_steps(start)
    return cost_after_loop(start), after_loop, after_step
