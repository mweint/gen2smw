"""Find the phrases that a song repeats.

A phrase that starts with a bar can also be played higher or lower, by $FA$02, if it's about a bar or more.

A phrase is one to four whole bars, a whole section, or at least half of one bar. A part of a bar needs four notes
or more, a whole bar three, and several bars two. If a phrase is itself something that repeats, like abab, only that
counts: ab.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from typing import NamedTuple

import numpy as np

from gen2smw.loops.song_steps import Channel, Phrase, Shape, SongSteps
from gen2smw.loops.steps import PHRASE_NOTES, Step, common_start, ticks_in
from gen2smw.loops.variants import find_variants
from gen2smw.score.notation import PHRASE_BARS

OFTEN = 3  # times
MUCH_TO_READ = 12  # what a part of a bar costs to read if it's worth a label for two places
MOST_MISSING = 0.5  # of the last bar that a tune can lack; it's cut where that bar starts if it lacks more

Places = dict[Phrase, list[int]]  # where phrases start


@dataclass
class Phrases:
    """The phrases that could be labeled."""

    places: Places = field(default_factory=dict)
    missing: dict[Phrase, float] = field(default_factory=dict)  # for parts of a bar, how much of it they leave out
    only_if_often: set[Phrase] = field(default_factory=set)  # the ones that aren't worth a label for two places
    cut_short: set[Phrase] = field(default_factory=set)  # parts of one bar that most often go on in the same way

    def comes_often_enough(self, phrase: Phrase, times: int) -> bool:
        return times >= OFTEN or phrase not in self.only_if_often


def find_phrases(song: SongSteps) -> Phrases:
    """The phrases that come more than once, and where they can be played, higher or lower too."""
    phrases = Phrases()
    for channel in song.channels:
        _add_possible(phrases, channel, song)
        _add_tunes(phrases, channel, song)
    _add_variants(phrases, song)
    others = _moved_places(phrases, song)
    phrases.places = {phrase: starts for phrase, starts in phrases.places.items()
                      if len(starts) > 1 or phrase in others.only_moved}
    _shorten_to_units(phrases, song)
    phrases.places = _all_places(phrases.places, song)
    phrases.only_if_often |= {phrase for phrase, starts in phrases.places.items()
                              if phrase in phrases.missing and _is_rest_of_rhythm(phrase, starts, song)}
    phrases.cut_short |= {phrase for phrase, starts in phrases.places.items()
                          if song.length(phrase, starts[0]) < song.bar and _goes_on_the_same(phrase, starts, song)}
    for phrase, starts in others.places.items():
        if phrase in phrases.places:
            phrases.places[phrase] = sorted({*phrases.places[phrase], *starts})
    return phrases


class _Moved(NamedTuple):
    """Where phrases are played higher or lower."""

    places: Places
    only_moved: set[Phrase]  # the ones that never come again as they are


def could_be_phrase(start: np.ndarray, end: np.ndarray, song: SongSteps, anywhere: bool = False) -> np.ndarray:
    """Whether a phrase could go from one tick to another.

    It's half a bar or more, and either stays in one bar, or is made of whole bars. Those are in the same
    four bars of the song, or a section of four, eight, twelve and so on. The first can lack its first beat.
    Up to four bars that come back later can be `anywhere`.
    """
    bar, beat, four_bars = song.bar, song.beat, song.four_bars
    section = (start % four_bars < beat) & (end % four_bars == 0)
    close = end - start <= four_bars if anywhere else start // four_bars == (end - 1) // four_bars
    whole_bars = (start % bar < beat) & (end % bar == 0) & close
    ends_well = (end % beat == 0) | (start % bar == 0) & (end % (beat // 2) == 0)
    part_of_bar = ends_well & (start // bar == (end - 1) // bar)
    return (end - start >= song.half_bar) & (section | whole_bars | part_of_bar)


def _add_possible(phrases: Phrases, channel: Channel, song: SongSteps) -> None:
    """Add every phrase there could be in a channel."""
    for start, end in _possible_phrases(channel, song):
        phrase = song.ids[channel.start + start:channel.start + end]
        phrases.places.setdefault(phrase, []).append(channel.start + start)
        ticks = channel.snapped[end] - channel.snapped[start]
        if ticks % song.bar:
            phrases.missing[phrase] = _missing(ticks, song)
        if _is_short(ticks, song) and song.cost(phrase, channel.start + start) < MUCH_TO_READ:
            phrases.only_if_often.add(phrase)


def _possible_phrases(channel: Channel, song: SongSteps) -> Iterator[tuple[int, int]]:
    """The first step of every phrase there could be, and the one after its last, counted from the channel's start.

    It starts with a bar, or else with a note that's on a beat or comes after a rest. It ends with a bar or a beat.
    """
    is_note = [bool(step.event) for step in channel.steps]
    notes_before = np.cumsum([0, *is_note])
    after_note = np.array([True, *is_note])
    on_bar_line = channel.snapped % song.bar == 0
    on_beat = channel.snapped % song.beat == 0
    for start in range(len(channel.steps)):
        if on_bar_line[start] or is_note[start] and (on_beat[start] or not after_note[start]):
            length = channel.ticks - channel.ticks[start]
            fewest_notes = np.where(length > song.bar, 2, np.where(length == song.bar, PHRASE_NOTES - 1, PHRASE_NOTES))
            can_end = after_note | on_bar_line if is_note[start] else on_bar_line
            ends = (can_end & (length >= song.half_bar) & (notes_before - notes_before[start] >= fewest_notes)
                    & could_be_phrase(channel.snapped[start], channel.snapped, song, anywhere=True))
            for end in np.flatnonzero(ends).tolist():
                yield start, end


def _moved_places(phrases: Phrases, song: SongSteps) -> _Moved:
    """Where each phrase of about a bar or more is also played with a bar, but higher or lower.

    If something never comes again as it is, the first one of all that only differ in that stands for them.
    """
    alike: dict[Shape, list[Phrase]] = defaultdict(list)
    for phrase, starts in phrases.places.items():
        starts_bar = all(song.snapped[start] % song.bar == 0 for start in starts)
        if starts_bar and phrase not in phrases.only_if_often and (shape := song.shape(starts[0], len(phrase))):
            alike[shape].append(phrase)
    moved = _Moved({}, set())
    for same in alike.values():
        repeated = [phrase for phrase in same if len(phrases.places[phrase]) > 1]
        if not repeated and len(same) > 1:
            repeated = [min(same, key=phrases.places.get)]
            moved.only_moved.update(repeated)
        for phrase in repeated:
            moved.places[phrase] = [start for other in same if other != phrase for start in phrases.places[other]]
    return moved


def _add_tunes(phrases: Phrases, channel: Channel, song: SongSteps) -> None:
    """Add tunes of several bars that are played again right away with another ending, up to that ending.

    They start with the bar, or later in its first beat if what comes before that is different.
    """
    tunes: dict[Phrase, set[int]] = defaultdict(set)
    places = {song.ticks[place]: place for place in range(channel.start, channel.end)
              if song.ticks[place] % song.bar < song.beat}
    for (tick, first), bars in product(places.items(), range(2, PHRASE_BARS + 1)):
        second = places.get(tick + bars * song.bar)
        if second and (tick % song.bar == 0 or song.ids[first - 1] != song.ids[second - 1]):
            same = common_start([song.steps[first:second], song.steps[second:channel.end]])
            ticks = ticks_in(same)
            if _is_tune(same) and song.bar < ticks < bars * song.bar and _missing(ticks, song) <= MOST_MISSING:
                tune = song.ids[first:first + len(same)]
                tunes[tune] |= {first, second}
                phrases.missing[tune] = _missing(ticks, song)
    for tune, starts in tunes.items():
        phrases.places[tune] = phrases.places.get(tune, []) + sorted(starts)


def _add_variants(phrases: Phrases, song: SongSteps) -> None:
    """Add what tunes of several bars have in common if only a few notes at one end are different."""
    for phrase, starts, ticks in find_variants(song):
        if _missing(ticks, song) <= MOST_MISSING and _is_tune(song.steps[starts[0]:starts[0] + len(phrase)]):
            phrases.places[phrase] = sorted({*phrases.places.get(phrase, []), *starts})
            phrases.missing[phrase] = _missing(ticks, song)


def _is_tune(steps: tuple[Step, ...]) -> bool:
    """A rhythm is heard bar by bar, so that doesn't count."""
    return len({step.event.pitch for step in steps if step.event}) > 1


def _shorten_to_units(phrases: Phrases, song: SongSteps) -> None:
    """If a phrase is the same thing several times, label only that, unless it has just one note."""
    for phrase in list(phrases.places):
        size = _repeating_size(phrase)
        first = phrases.places[phrase][0]
        steps = song.steps[first:first + size]
        if size == len(phrase) or sum(bool(step.event) for step in steps) < 2:
            continue
        unit = phrase[:size]
        starts = {start + n for start in phrases.places.pop(phrase) for n in range(0, len(phrase), size)}
        phrases.places[unit] = sorted(starts.union(phrases.places.get(unit, ())))
        phrases.missing[unit] = _missing(ticks_in(steps), song)
        if _is_short(ticks_in(steps), song):
            phrases.only_if_often.add(unit)


def _repeating_size(phrase: Phrase) -> int:
    """How many steps the shortest part has that makes up the whole phrase by repeating."""
    return next(size for size in range(1, len(phrase) + 1) if phrase == phrase[:size] * (len(phrase) // size))


def _all_places(usual: Places, song: SongSteps) -> Places:
    """Every place where these phrases can be played. One that has at least twice as many as usual keeps the usual ones.

    If one usually starts late, because a note is held into its bar, it can also be played again after another
    note or a rest.
    """
    delays = {phrase: {song.ticks[start] % song.beat for start in starts} for phrase, starts in usual.items()}
    found: Places = {phrase: [] for phrase in usual}
    for start, phrase in _runs({len(phrase) for phrase in usual}, song):
        if phrase in usual:
            first_tick, last_tick = song.ticks[start], song.ticks[start + len(phrase) - 1]
            starts_as_usual = first_tick % song.beat in delays[phrase]
            in_four_bars = first_tick // song.four_bars == last_tick // song.four_bars
            if starts_as_usual and in_four_bars or start in usual[phrase]:
                found[phrase].append(start)
    return {phrase: starts if len(starts) < 2 * len(usual[phrase]) else usual[phrase]
            for phrase, starts in found.items()}


def _runs(sizes: set[int], song: SongSteps) -> Iterator[tuple[int, Phrase]]:
    """Everything in the song that has one of these numbers of steps, and where it starts."""
    for size in sizes:
        for channel in song.channels:
            for start in range(channel.start, channel.end - size + 1):
                yield start, song.ids[start:start + size]


def _is_rest_of_rhythm(phrase: Phrase, starts: list[int], song: SongSteps) -> bool:
    """Whether a part of a bar is on one drum and comes after other notes. A rhythm is heard from the bar line."""
    steps = song.steps[starts[0]:starts[0] + len(phrase)]
    drums = {(step.event.instrument, step.event.pitch) for step in steps if step.event}
    return len(drums) == 1 and any(_follows_notes(start, song) for start in starts)


def _goes_on_the_same(phrase: Phrase, starts: list[int], song: SongSteps) -> bool:
    """Whether a phrase has the same steps after it until the bar is over, or before it, in most of its places."""
    for rests in ([_rest_of_bar(start + len(phrase), song, 1) for start in starts],
                  [_rest_of_bar(start, song, -1) for start in starts]):
        same, times = Counter(rests).most_common(1)[0]
        if same and times > max(len(starts) / 2, 1):
            return True
    return False


def _rest_of_bar(place: int, song: SongSteps, direction: int) -> Phrase:
    """The steps from a place until the next bar line, or back to the last one if `direction` is -1."""
    end = place
    while 0 < end < len(song.steps) and song.snapped[end] % song.bar:
        end += direction
    return song.ids[min(place, end):max(place, end)]


def _follows_notes(place: int, song: SongSteps) -> bool:
    """Whether there are notes in the same bar before a step."""
    tick = song.ticks[place]
    bar_start = tick - tick % song.bar
    for before in reversed(range(place)):
        if not bar_start <= song.ticks[before] < tick:  # in another bar or channel
            return False
        if song.steps[before].event:
            return True
    return False


def _missing(ticks: int, song: SongSteps) -> float:
    """How much of its last bar something leaves out."""
    return -ticks % song.bar / song.bar


def _is_short(ticks: int, song: SongSteps) -> bool:
    return ticks < song.bar - song.beat
