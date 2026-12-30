"""Find the phrases that a song repeats and turn them into AddmusicK loops.

A phrase is one to four whole bars, a whole section, or at least half of one bar, and has four notes or
more. If it goes on for several bars, two are enough. What counts is how much there is to read, not how
many bytes it takes: a phrase that comes again is played by its number.

There are two kinds of loops: [ ] can get a label, to be played again later, and [[ ]] can't. Each can
go inside the other, but not inside its own kind.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import accumulate, pairwise, permutations, product, takewhile

import numpy as np

from porting.genesis.score import TICKS, Event

PHRASE = 4  # bars
NOTES = 4  # the fewest in a phrase that is played by its number, or one less if it is a whole bar
ROLL = 4  # the most hits that are looped inside a beat
TIMES = 3  # the fewest that a part of a bar is played by its number
# What it costs to read something, compared with a note
LOOP = 1  # the brackets of a loop
NUMBER = 0.5  # playing a phrase again
PART = 1  # and how much more that is for a part of a bar, times how much of the bar is missing


@dataclass(frozen=True)
class Step:
    """A note, or a rest if there is no event."""

    ticks: int
    event: Event | None
    first: int = field(compare=False)  # what it costs to read at the start of a loop
    later: int = field(compare=False)  # and anywhere else
    bend: bool = False  # whether the tuning is changed before it, so that notes can bend down
    unbend: bool = False  # whether it goes back to normal after it


@dataclass(frozen=True)
class Loop:
    body: tuple[Step | Loop, ...]
    times: int
    double: bool  # [[ ]]
    phrase: bool = field(default=False, compare=False)  # whether it is played by its number


Parts = tuple[Step | Loop, ...]
Ids = tuple[int, ...]  # what a phrase is made of: a number for each different step
Phrases = dict[Ids, list[int]]  # and where it starts
Place = tuple[int, int]  # a channel and a bar


def fold(channels: list[list[Step]], bar: int) -> list[Parts]:
    """Fold every channel. [ ] loops with the same body can share a label, even across channels."""
    return _grown(_Folder(channels, bar).fold(), bar)


def _grown(channels: list[Parts], bar: int) -> list[Parts]:
    """Let a phrase that starts or ends inside a bar go on to the first note that isn't the same everywhere.

    It only goes back over a bar line for at least half a bar.
    """
    for way, over, least in (1, 0, 0), (-1, 0, 0), (-1, bar, bar // 2):
        plays: dict[Parts, list[Parts]] = {}
        for parts in channels:
            _next_to(parts, 0, bar, way, over, plays)
        more = {body: _same(nexts) for body, nexts in plays.items() if len(nexts) > 1}
        more = {body: steps for body, steps in more.items() if sum(step.ticks for step in steps) >= least}
        channels = [_with(parts, way, {body: steps for body, steps in more.items() if steps}) for parts in channels]
    return channels


def _next_to(parts: Parts, at: int, bar: int, way: int, over: int, plays: dict[Parts, list[Parts]]) -> None:
    """Collect the steps right after each phrase, or right before it, in the bar where it ends or starts.

    `over` is how many ticks of the bar next to that one count too.
    """
    for i, part in enumerate(parts):
        ticks = sum(step.ticks for step in steps_in((part,)))
        if isinstance(part, Loop):
            if part.phrase:
                room = over + (-(at + ticks) % bar if way > 0 else at % bar)
                near: list[Step] = []
                for step in parts[i + 1:] if way > 0 else reversed(parts[:i]):
                    if part.times > 1 or isinstance(step, Loop) or (room := room - step.ticks) < 0:
                        break
                    near.append(step)
                plays.setdefault(part.body, []).append(tuple(near))
            _next_to(part.body, at, bar, way, over, plays)
        at += ticks


def _same(runs: list[Parts]) -> Parts:
    """What some steps start with in common, up to the last note."""
    same = [steps[0] for steps in takewhile(lambda steps: len(set(steps)) == 1, zip(*runs))]
    return tuple(same[:max((i + 1 for i, step in enumerate(same) if step.event), default=0)])


def _with(parts: Parts, way: int, more: dict[Parts, Parts]) -> Parts:
    """The same steps with some of them moved into the phrases next to them."""
    out: list[Step | Loop] = []
    skip = 0
    for part in parts if way > 0 else reversed(parts):
        if skip:
            skip -= 1
        elif isinstance(part, Loop):
            steps = more.get(part.body, ()) if part.phrase else ()
            skip = len(steps)
            body = _with(part.body, way, more)
            out.append(replace(part, body=body + steps if way > 0 else steps[::-1] + body))
        else:
            out.append(part)
    return tuple(out if way > 0 else reversed(out))


def written_twice(channels: list[Parts], bar: int) -> list[tuple[Place, Place]]:
    """Places with a phrase that should have been played by its number, and where it was before.

    A numbered phrase can't hold another one, so what it repeats from elsewhere doesn't count.
    """
    song = _Song([steps_in(parts) for parts in channels], bar)
    runs = [run for parts, (lo, _) in zip(channels, song.channels) for run in _written(parts, lo)]
    found: dict[Place, Place] = {}
    for ids, starts in song.phrases(runs).items():
        apart = starts[:1]
        for at in starts:
            if at >= apart[-1] + len(ids):
                apart.append(at)
        if song.saved(ids, apart) >= 0 and song.often(ids, len(apart)):
            found |= {song.place(at): song.place(apart[0]) for at in apart[1:]}
    return sorted(found.items())


def steps_in(parts: Parts) -> list[Step]:
    """All steps, in the order they play."""
    steps: list[Step] = []
    for part in parts:
        steps += steps_in(part.body) * part.times if isinstance(part, Loop) else [part]
    return steps


def _written(parts: Parts, at: int) -> Iterator[tuple[int, int]]:
    """Which steps in a row aren't in a [ ] loop. `at` is the number of the first step."""
    start = at
    for part in parts:
        if isinstance(part, Loop):
            yield start, at
            if part.double:
                yield from _written(part.body, at)
            start = at + len(steps_in((part,)))
            at = start
        else:
            at += 1
    yield start, at


def _line(steps: list[Step], bar: int) -> np.ndarray:
    """The tick where each step starts, with the first step of each beat put right on it.

    If a note is held into a bar, the phrase there starts with the next note.
    """
    time, beat = np.cumsum([0, *(step.ticks for step in steps)]), bar // 4
    return np.where(np.diff(time // beat, prepend=-1) > 0, time // beat * beat, time)


def _spans(steps: list[Step], line: np.ndarray, bar: int) -> Iterator[tuple[int, int]]:
    """Every phrase there could be in some steps.

    It starts with a bar, or else with a note that's on a beat or comes after a rest. It ends with a bar or
    a beat.
    """
    notes = np.cumsum([0, *(bool(step.event) for step in steps)])
    time = np.cumsum([0, *(step.ticks for step in steps)])
    heard = np.array([True, *(bool(step.event) for step in steps)])  # whether a note ends there
    for start, step in enumerate(steps):
        rested = start > 0 and not steps[start - 1].event
        if line[start] % bar == 0 or step.event and (line[start] % (bar // 4) == 0 or rested):
            full = (time - time[start]) % bar == 0
            fewest = np.where(time - time[start] > bar, 2, NOTES - full)
            able = _is_phrase(line[start], line, bar, anywhere=True) & (notes - notes[start] >= fewest)
            able &= time - time[start] >= bar // 2
            able &= heard | (line % bar == 0) if step.event else line % bar == 0
            for end in np.flatnonzero(able).tolist():
                yield start, end


def _is_phrase(start: np.ndarray, end: np.ndarray, bar: int, anywhere: bool = False) -> np.ndarray:
    """Whether a phrase could go from one tick to another.

    It's half a bar or more, and either stays in one bar, or is made of whole bars. Those are in the same
    four bars of the song, or a section of four, eight, twelve and so on. The first can lack its first beat.
    Up to four bars that come back later can be `anywhere`.
    """
    beat, four = bar // 4, PHRASE * bar
    section = (start % four < beat) & (end % four == 0)
    whole = (start % bar < beat) & (end % bar == 0) & (
        (end - start <= four) if anywhere else (start // four == (end - 1) // four))
    part = ((end % beat == 0) | (start % bar == 0) & (end % (beat // 2) == 0)) & (
        start // bar == (end - 1) // bar)
    return (end - start >= bar // 2) & (section | whole | part)


def _around(ids: Ids, other: Ids) -> list[Ids]:
    """What is left of another phrase before, between and after the places where this one is in it."""
    left, start, at = [], 0, 0
    while at <= len(other) - len(ids):
        if other[at:at + len(ids)] == ids:
            left.append(other[start:at])
            start = at = at + len(ids)
        else:
            at += 1
    return [*left, other[start:]] if left else []


def _overlap(one: Ids, starts: list[int], other: Ids, places: list[int]) -> bool:
    return any(at < place + len(other) and place < at + len(one) for at in starts for place in places)


@dataclass(frozen=True)
class _Text:
    """The shortest way to write some steps."""

    size: float  # what it costs to read
    parts: Parts
    played: tuple[Ids, ...]  # by their number, once for each place
    inside: tuple[Ids, ...]  # the ones of those in a [[ ]] loop


Texts = dict[tuple[int, int, bool], _Text]  # by the first and last step, and whether [[ ]] is allowed


@dataclass(frozen=True)
class _Choice:
    """A loop that could go somewhere."""

    cost: float  # to read
    steps: int  # in its body
    times: int
    double: bool
    label: Ids | None = None  # which phrase it is, if it's labelled


class _Song:
    """The steps of all channels in one row, and the phrases in them."""

    def __init__(self, channels: list[list[Step]], bar: int) -> None:
        self.bar = bar
        self.steps = [step for channel in channels for step in channel]
        self.channels = list(pairwise(accumulate(map(len, channels), initial=0)))
        numbers: dict[Step, int] = {}
        self.ids = [numbers.setdefault(step, len(numbers)) for step in self.steps]
        self.missing: dict[Ids, float] = {}  # for parts of a bar, how much of it they leave out
        self.short: set[Ids] = set()  # the ones that need three places
        self.lines = np.concatenate([*(_line(channel, bar)[:-1] for channel in channels), [0]])
        self.ticks = [tick for channel in channels for tick in accumulate((s.ticks for s in channel[:-1]), initial=0)]

    def place(self, at: int) -> Place:
        return next(i for i, (_, hi) in enumerate(self.channels) if at < hi), self.ticks[at] // self.bar + 1

    def saved(self, ids: Ids, starts: list[int]) -> float:
        """How much less there is to read if a phrase is played by its number."""
        written = sum(step.later for step in self.steps[starts[0]:starts[0] + len(ids)])
        return written * (len(starts) - 1) - LOOP - self.number(ids) * len(starts)

    def often(self, ids: Ids, times: int) -> bool:
        """Whether a phrase comes often enough to be played by its number."""
        return times >= TIMES or ids not in self.short

    def number(self, ids: Ids) -> float:
        """What it costs to read a phrase's number."""
        return NUMBER + PART * self.missing.get(ids, 0)

    def phrases(self, runs: list[tuple[int, int]]) -> Phrases:
        """The phrases that come more than once in some runs of steps.

        If one usually starts late, because a note is held into its bar, it can also be played again
        after another note or a rest.
        """
        beat, four = self.bar // 4, PHRASE * self.bar
        usual: Phrases = {}
        for lo, hi in self.channels:
            line = _line(self.steps[lo:hi], self.bar)
            for first, last in runs:
                if lo <= first < last <= hi:
                    for start, end in _spans(self.steps[first:last], line[first - lo:last - lo + 1], self.bar):
                        ids = tuple(self.ids[first + start:first + end])
                        usual.setdefault(ids, []).append(first + start)
                        ticks = line[first - lo + end] - line[first - lo + start]
                        if left := -ticks % self.bar:
                            self.missing[ids] = left / self.bar
                        if ticks < self.bar - beat:
                            self.short.add(ids)
            for ids, starts in self._endings(lo, hi).items():
                inside = [at for at in starts if any(first <= at and at + len(ids) <= last for first, last in runs)]
                usual[ids] = usual.get(ids, []) + inside
                self.missing[ids] = -self._length(starts[0], len(ids)) % self.bar / self.bar
        usual = {ids: starts for ids, starts in usual.items() if len(starts) > 1}
        for ids in list(usual):
            unit = self._unit(ids)
            if unit != ids:  # what is numbered is the shortest thing that repeats
                again = {at + n for at in usual.pop(ids) for n in range(0, len(ids), len(unit))}
                usual[unit] = sorted(again.union(usual.get(unit, ())))
        late = {ids: {self.ticks[at] % beat for at in starts} for ids, starts in usual.items()}
        found: Phrases = {ids: [] for ids in usual}
        for size in {len(ids) for ids in usual}:
            for first, last in runs:
                for at in range(first, last - size + 1):
                    ids = tuple(self.ids[at:at + size])
                    if ids in usual and (at in usual[ids] or self.ticks[at] % beat in late[ids]
                                         and self.ticks[at] // four == self.ticks[at + size - 1] // four):
                        found[ids].append(at)
        found = {ids: starts if len(starts) < 2 * len(usual[ids]) else usual[ids] for ids, starts in found.items()}
        self.short |= {ids for ids, starts in found.items()
                       if ids in self.missing and self._is_rest_of_rhythm(ids, starts)}
        return found

    def _length(self, at: int, size: int) -> int:
        return sum(step.ticks for step in self.steps[at:at + size])

    def _endings(self, lo: int, hi: int) -> Phrases:
        """Tunes of several bars that are played again right away with another ending, up to that ending.

        A rhythm is heard bar by bar, so that doesn't count.
        """
        found: dict[Ids, set[int]] = defaultdict(set)
        bars = {self.ticks[at] // self.bar: at for at in range(lo, hi) if self.ticks[at] % self.bar == 0}
        for (bar, one), more in product(bars.items(), range(2, PHRASE + 1)):
            if bar + more in bars:
                two = bars[bar + more]
                same = _same([tuple(self.steps[one:two]), tuple(self.steps[two:hi])])
                tune = len({step.event.pitch for step in same if step.event}) > 1
                if tune and (more - 1) * self.bar < self._length(one, len(same)) < more * self.bar:
                    found[tuple(self.ids[one:one + len(same)])] |= {one, two}
        return {ids: sorted(starts) for ids, starts in found.items()}

    def _is_rest_of_rhythm(self, ids: Ids, starts: list[int]) -> bool:
        """Whether a part of a bar is on one drum and comes after other notes. A rhythm is heard from the bar line."""
        steps = self.steps[starts[0]:starts[0] + len(ids)]
        return len({(step.event.instrument, step.event.pitch) for step in steps if step.event}) == 1 and any(
            self.steps[i].event and self.ticks[at] - self.ticks[at] % self.bar <= self.ticks[i] < self.ticks[at]
            for at in starts for i in range(max(at - self.bar // TICKS, 0), at))

    def _unit(self, ids: Ids) -> Ids:
        """The shortest part that makes up a whole phrase by repeating, if that has two notes or more."""
        size = next(size for size in range(1, len(ids) + 1) if ids == ids[:size] * (len(ids) // size))
        steps = [self.steps[self.ids.index(number)] for number in ids[:size]]
        if size == len(ids) or sum(bool(step.event) for step in steps) < 2:
            return ids
        ticks = sum(step.ticks for step in steps)
        self.missing[ids[:size]] = -ticks % self.bar / self.bar
        if ticks < self.bar * 3 // 4:
            self.short.add(ids[:size])
        return ids[:size]


class _Folder(_Song):
    def __init__(self, channels: list[list[Step]], bar: int) -> None:
        super().__init__(channels, bar)
        self.repeats = [again for lo, hi in self.channels for again in self._repeats(lo, hi)]
        self.labelled: list[dict[int, Ids]] = []  # the phrases to use at each step, by how many steps they have
        self.inside: set[Ids] = set()  # the ones that are played inside a [[ ]] loop, so they can't have one
        self.known: Texts = {}
        self.body = cache(lambda lo, hi, double=True: self._shortest(lo, hi, double, single=False))

    def fold(self) -> list[Parts]:
        """Add and split labelled phrases as long as that leaves less to read."""
        phrases = self.phrases(self.channels)
        saved = {ids: self.saved(ids, starts) for ids, starts in phrases.items()}
        able = sorted((ids for ids in phrases if saved[ids] >= 0), key=saved.get, reverse=True)
        kept: Phrases = {}
        texts, cost = self._texts(kept, kept, {})
        tried: set[frozenset[Ids]] = set()

        def attempt(new: Phrases) -> None:
            nonlocal kept, texts, cost
            if (names := frozenset(new)) in tried:
                return
            tried.add(names)
            again, less = self._texts(new, kept, texts)
            played = Counter(ids for lo, hi in self.channels for ids in again[lo, hi, True].played)
            if less < cost and all(self.often(ids, played[ids]) for ids in new):
                kept, texts, cost = new, again, less

        before = (math.inf, 0)
        while cost < before:
            before = cost
            for ids in able:
                if ids not in kept:
                    new = {ids: phrases[ids]}
                    apart = {other: at for other, at in kept.items() if not _overlap(ids, new[ids], other, at)}
                    pieces = [piece for other in kept.keys() - apart.keys() for piece in _around(ids, other)]
                    attempt(kept | new)
                    attempt(apart | new)
                    ends = (next((piece[n:] for n in range(len(piece)) if piece[n:] in phrases), None)
                            for piece in pieces)
                    attempt(apart | new | {end: phrases[end] for end in ends if end})
            for ids in list(kept):  # part of a phrase may be used in more places than all of it
                rest = {other: at for other, at in kept.items() if other != ids}
                attempt(rest)
                for cut in range(1, len(ids)):
                    if ids[:cut] in phrases and ids[cut:] in phrases:
                        attempt(rest | {half: phrases[half] for half in (ids[:cut], ids[cut:])})
            for one, two in permutations(kept, 2):
                if one in kept and two in kept:  # not joined yet
                    rest = {ids: starts for ids, starts in kept.items() if ids not in (one, two)}
                    if self._are_one(one, two, kept):
                        attempt(rest | {one + two: kept[one]})
                    elif self._are_endings(one, two, kept):
                        attempt(rest | {one[:-1]: sorted(kept[one] + kept[two])})
        self._label(kept)
        self.inside = {ids for lo, hi in self.channels for ids in texts[lo, hi, True].inside}
        self.known = {}
        return [self._shortest(lo, hi).parts for lo, hi in self.channels]

    def _are_one(self, one: Ids, two: Ids, kept: Phrases) -> bool:
        """Whether two phrases are only played one right after the other, as a section or the start of one.

        Up to a bar can be missing before them, where something else leads in.
        """
        return kept[two] == [at + len(one) for at in kept[one]] and all(
            self.lines[at] % (PHRASE * self.bar) <= self.bar for at in kept[one])

    def _are_endings(self, one: Ids, two: Ids, kept: Phrases) -> bool:
        """Whether two phrases of whole bars are the same up to the last note."""
        return one[:-1] == two[:-1] and all(self.lines[at + len(one)] % self.bar == 0 for at in kept[one] + kept[two])

    def _label(self, phrases: Phrases) -> None:
        self.labelled = [{} for _ in range(len(self.steps) + 1)]
        for ids, starts in phrases.items():
            for at in starts:
                self.labelled[at][len(ids)] = ids

    def _texts(self, phrases: Phrases, before: Phrases, texts: Texts) -> tuple[Texts, tuple[float, int]]:
        """The song with these phrases labelled, and what it all costs. `texts` is the same with `before`.

        If two ways cost the same, the one with more phrases is better.
        """
        self._label(phrases)
        changed = [at for ids in phrases.keys() ^ before.keys() for at in (phrases | before)[ids]]
        self.known = {(lo, hi, double): text for (lo, hi, double), text in texts.items()
                      if not any(lo <= at < hi for at in changed)}
        bodies = sum(self.body(starts[0], starts[0] + len(ids)).size + LOOP for ids, starts in phrases.items())
        return self.known, (sum(self._text(lo, hi, True).size for lo, hi in self.channels) + bodies, -len(phrases))

    def _text(self, lo: int, hi: int, double: bool) -> _Text:
        """The shortest text with the phrases that are labelled now."""
        if (lo, hi, double) not in self.known:
            self.known[lo, hi, double] = self._shortest(lo, hi, double)
        return self.known[lo, hi, double]

    def _shortest(self, lo: int, hi: int, double: bool = True, single: bool = True) -> _Text:
        """`double` and `single` say which kinds of loop may be used."""
        # The cost from each step to the end, and the loop to start there if any. A step costs more after a loop.
        first: dict[int, tuple[float, _Choice | None]] = {hi: (0, None)}
        later = dict(first)
        for at in reversed(range(lo, hi)):
            loop = min(((choice.cost + first[at + choice.steps * choice.times][0], choice)
                        for choice in self._choices(at, hi, double, single)), default=None,
                       key=lambda way: (way[0], -way[1].steps * way[1].times))  # as good: the one that plays more
            for way, cost in (first, self.steps[at].first), (later, self.steps[at].later):
                step = cost + later[at + 1][0], None
                way[at] = loop if loop and loop[0] < step[0] else step

        parts: list[Step | Loop] = []
        played: list[Ids] = []
        inside: list[Ids] = []
        at, choice = lo, first[lo][1]
        while at < hi:
            if choice:
                end = at + choice.steps
                if choice.double:
                    inner = self._text(at, end, False) if single else self.body(at, end, False)
                elif choice.label is None:
                    inner = self.body(at, end, double)
                else:
                    inner = self.body(at, end, choice.label not in self.inside)
                    played.append(choice.label)
                parts.append(Loop(inner.parts, choice.times, choice.double, choice.label is not None))
                played += inner.played
                inside += inner.played if choice.double else ()
                at += choice.steps * choice.times
                choice = first[at][1]
            else:
                parts.append(self.steps[at])
                at += 1
                choice = later[at][1]
        return _Text(first[lo][0], tuple(parts), tuple(played), tuple(inside))

    def _choices(self, at: int, hi: int, double: bool, single: bool) -> Iterator[_Choice]:
        if single:
            for size, label in self.labelled[at].items():
                times = 1
                while at + size * times <= hi:
                    yield _Choice(self.number(label), size, times, False, label)
                    if self.labelled[at + size * times].get(size) != label:
                        break
                    times += 1
        for size, times in self.repeats[at]:
            times = min(times, (hi - at) // size)
            if times > 1 and double:
                inner = self._text(at, at + size, False) if single else self.body(at, at + size, False)
                yield _Choice(LOOP + inner.size, size, times, True)
            if times > 1 and single:
                yield _Choice(LOOP + self.body(at, at + size, double).size, size, times, False)

    def _is_roll(self, steps: list[Step]) -> bool:
        """Whether these are hits on different drums, right after each other."""
        return all(step.event for step in steps) and len({step.event.instrument for step in steps}) > 1

    def _repeats(self, lo: int, hi: int) -> list[list[tuple[int, int]]]:
        """For each step, how many steps repeat right away from there, and how many times.

        These can be phrases, whole sections, or something short that fills up whole bars.
        """
        out: list[list[tuple[int, int]]] = [[] for _ in range(lo, hi)]
        ids = np.array(self.ids[lo:hi])
        line = _line(self.steps[lo:hi], self.bar)
        time = np.cumsum([0, *(step.ticks for step in self.steps[lo:hi])])
        for size in range(1, len(ids) // 2 + 1):
            places = np.arange(len(ids) - size)
            differ = np.flatnonzero(np.append(ids[size:] != ids[:-size], True))
            same = differ[np.searchsorted(differ, places)] - places
            start, end = line[places], line[places + size]
            four, length = PHRASE * self.bar, time[places + size] - time[places]
            section = (length % four == 0) & ((start % four == 0) | (end % four == 0))
            rolls = [start % (self.bar // 4) == 0 and self._is_roll(self.steps[lo + at:lo + at + size])
                     for at, start in enumerate(start)] if size <= ROLL else np.zeros(len(places), bool)
            able = (start % (self.bar // 2) == 0) & (_is_phrase(start, end, self.bar)
                                                     | (end - start < self.bar // 2)) | section | rolls
            for at in np.flatnonzero((same >= size) & able).tolist():
                times, ticks = int(same[at]) // size + 1, int(time[at + size] - time[at])
                if ticks < self.bar // 2:
                    fill = self.bar // 4 if rolls[at] else self.bar
                    times -= times % (math.lcm(ticks, fill) // ticks)
                if times > 1 and not any(size % part == 0 and part * count >= size * times for part, count in out[at]):
                    out[at].append((size, times))
        return out
