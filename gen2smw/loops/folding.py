"""Fold the repeats of a song into AddmusicK loops, so that there's as little to read as possible.

There are two kinds of loops: [ ] can get a label, to be played again later by its number, and [[ ]] can't. Each
can go inside the other, but not inside its own kind.

1. `phrases` finds everything that comes more than once and could be a phrase.
2. The search below picks the phrases to label. It starts with none and tries one change after another: add a
   phrase, drop one, cut one in two, or make one of two. A change stays if it leaves less to read. When none
   does anymore, the search is done.
3. For every try, `shortest` writes the whole song with those phrases labeled, and says how much there is to
   read. It can also loop what `repeats` finds: things that are played several times in a row.
4. At the end, `growing` lets the phrases go on to the first note that isn't the same everywhere.

A phrase can be played higher or lower than it's written. The first time, it isn't.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import chain, permutations

from gen2smw.loops.growing import grow_phrases
from gen2smw.loops.phrases import Places, find_phrases
from gen2smw.loops.score_to_steps import score_to_steps
from gen2smw.loops.shortest import BRACKETS, MOVE, LabeledSong, LoopBodies, number_cost
from gen2smw.loops.song_steps import Phrase, SongSteps
from gen2smw.loops.steps import Loop, Parts, Step, loops_in, move
from gen2smw.score.notation import Score


def find_loops(score: Score) -> list[Parts]:
    """Fold every channel. [ ] loops with the same body can share a label, even across channels."""
    sections = fold(score_to_steps(score), score.bar, score.beat)
    if not score.loop:
        return sections
    return [intro + loop for intro, loop in zip(sections[::2], sections[1::2])]


def fold(channels: list[list[Step]], bar: int, beat: int) -> list[Parts]:
    """Fold channels, or parts of them, that are steps already. `bar` and `beat` are in ticks."""
    song = SongSteps(channels, bar, beat)
    return _written_as_first_played(grow_phrases(_Search(song).run().parts(), bar))


def _written_as_first_played(channels: list[Parts]) -> list[Parts]:
    """Write every phrase as high as it's played the first time."""
    first: dict[Parts, int] = {}
    for loop in chain.from_iterable(map(loops_in, channels)):
        first.setdefault(loop.body, loop.moved)

    def written(parts: Parts) -> Parts:
        return tuple(replace(part, body=written(move(part.body, first[part.body])), moved=part.moved - first[part.body])
                     if isinstance(part, Loop) else part for part in parts)

    return [written(parts) for parts in channels]


class _Search:
    """Looks for the phrases to label. `best` is the song with the ones that leave the least to read so far."""

    def __init__(self, song: SongSteps) -> None:
        self.song = song
        self.phrases = find_phrases(song)
        self.best = LabeledSong(LoopBodies(song), self.phrases, places={}, known={})
        self.tried: set[frozenset[Phrase]] = set()

    def run(self) -> LabeledSong:
        worthwhile = self._worthwhile()
        cost_before = None
        while self.best.cost != cost_before:
            cost_before = self.best.cost
            for phrase in worthwhile:
                if phrase not in self.best.places:
                    self._add(phrase)
            for phrase in list(self.best.places):
                self._drop_or_cut(phrase)
            for first, second in permutations(self.best.places, 2):
                if first in self.best.places and second in self.best.places:  # not joined yet
                    self._join(first, second)
        return self.best

    def _worthwhile(self) -> list[Phrase]:
        """The phrases that don't leave more to read when they're labeled, best first."""
        saved = {phrase: self._saved(phrase) for phrase in self.phrases.places}
        return sorted((phrase for phrase in saved if saved[phrase] >= 0), key=saved.get, reverse=True)

    def _saved(self, phrase: Phrase) -> float:
        """How much less there is to read if a phrase is played by its number."""
        starts = self.phrases.places[phrase]
        written_out = sum(step.later_cost for step in self.song.steps[starts[0]:starts[0] + len(phrase)])
        moves = sum(self.song.moved(phrase, start) != 0 for start in starts)
        numbers = number_cost(phrase, self.phrases) * len(starts) + MOVE * moves
        return written_out * (len(starts) - 1) - BRACKETS - numbers

    def _try(self, places: Places) -> None:
        """Label these phrases instead, if that leaves less to read and all of them are played often enough."""
        names = frozenset(places)
        if names in self.tried:
            return
        self.tried.add(names)
        song = self.best.relabel(places)
        if song.cost < self.best.cost:
            played = song.played()
            if all(self.phrases.comes_often_enough(phrase, played.count(phrase)) for phrase in places):
                self.best = song

    def _add(self, phrase: Phrase) -> None:
        """Label one more phrase: with those that overlap with it, without them, or with what it leaves of them."""
        labeled, new = self.best.places, self._places_of([phrase])
        apart = {other: starts for other, starts in labeled.items()
                 if not _overlap(phrase, new[phrase], other, starts)}
        self._try(labeled | new)
        self._try(apart | new)
        self._try(apart | new | self._places_of(self._ends_left(phrase, labeled.keys() - apart.keys())))

    def _places_of(self, phrases: Iterable[Phrase]) -> Places:
        return {phrase: self.phrases.places[phrase] for phrase in phrases}

    def _ends_left(self, phrase: Phrase, others: set[Phrase]) -> Iterator[Phrase]:
        """The pieces that are left of other phrases around this one, or as much of the end of each as is a phrase."""
        for other in others:
            for piece in _pieces_around(phrase, other):
                for start in range(len(piece)):
                    if piece[start:] in self.phrases.places:
                        yield piece[start:]
                        break

    def _drop_or_cut(self, phrase: Phrase) -> None:
        """Do without a phrase, or label its two halves, because they may be used in more places than all of it."""
        others = {other: starts for other, starts in self.best.places.items() if other != phrase}
        self._try(others)
        for cut in range(1, len(phrase)):
            halves = phrase[:cut], phrase[cut:]
            if all(half in self.phrases.places for half in halves):
                self._try(others | self._places_of(halves))

    def _join(self, first: Phrase, second: Phrase) -> None:
        """Label one phrase instead of two that belong together."""
        labeled = self.best.places
        others = {phrase: starts for phrase, starts in labeled.items() if phrase not in (first, second)}
        if self._are_one(first, second):
            self._try(others | {first + second: labeled[first]})
        elif self._differ_in_last_note(first, second):
            self._try(others | {first[:-1]: sorted(labeled[first] + labeled[second])})

    def _are_one(self, first: Phrase, second: Phrase) -> bool:
        """Whether two phrases are only played one right after the other, as a section or the start of one.

        Up to a bar can be missing before them, where something else leads in.
        """
        starts = self.best.places[first]
        follow = (self.best.places[second] == [start + len(first) for start in starts]
                  and all(self.song.moved(first, start) == self.song.moved(second, start + len(first))
                          for start in starts))
        return follow and all(self.song.snapped[start] % self.song.four_bars <= self.song.bar for start in starts)

    def _differ_in_last_note(self, first: Phrase, second: Phrase) -> bool:
        """Whether two phrases of whole bars are the same up to the last note."""
        ends = [start + len(first) for start in self.best.places[first] + self.best.places[second]]
        return first[:-1] == second[:-1] and all(self.song.snapped[end] % self.song.bar == 0 for end in ends)


def _overlap(phrase: Phrase, starts: list[int], other: Phrase, other_starts: list[int]) -> bool:
    """Whether they do anywhere. Only the last place of a phrase before the end of the other one can overlap with it."""
    in_order = [-len(phrase), *sorted(starts)]
    return any(in_order[bisect_left(in_order, start + len(other)) - 1] + len(phrase) > start for start in other_starts)


def _pieces_around(phrase: Phrase, other: Phrase) -> list[Phrase]:
    """What is left of another phrase before, between and after the places where this one is in it."""
    pieces: list[Phrase] = []
    piece_start = place = 0
    while place <= len(other) - len(phrase):
        if other[place:place + len(phrase)] == phrase:
            pieces.append(other[piece_start:place])
            piece_start = place = place + len(phrase)
        else:
            place += 1
    return [*pieces, other[piece_start:]] if pieces else []
