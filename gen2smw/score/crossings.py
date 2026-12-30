"""Keep two parts of the same instrument each in a channel of its own.

A game that plays two parts at once can give either of them to either voice at every note. You don't hear that, but
each channel then jumps between the parts. Where two channels start a note together, they can trade all that follows,
so that the higher part goes on in one of them and the lower part in the other. If two parts only cross now and then,
that's how they were composed, and they stay as they are.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator
from itertools import combinations, groupby, pairwise
from typing import NamedTuple

from gen2smw.instruments.instrument import Played, PlayedSounds
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import midi

NEAR = 0.5 * vgm.FRAME  # sounds that start together can be this far apart in the log
SCRAMBLED = 0.1  # the share of notes where a channel changes to another part if the game plays them on any free voice


class _Start(NamedTuple):
    """Where two channels start a sound together, by its place in each."""

    one: int
    other: int


def undo_crossings(played: Played, loop: range | None) -> Played:
    """Let channels trade until no two parts of the same instrument cross all the time."""
    channels, has_changed = dict(played), True
    while has_changed:
        has_changed = False
        for name, other_name in combinations(channels, 2):
            for start in reversed(_trades(channels[name], channels[other_name], loop)):
                one, other = channels[name], channels[other_name]
                channels[name] = one[:start.one] + other[start.other:]
                channels[other_name] = other[:start.other] + one[start.one:]
                has_changed = True
    return channels


def _trades(one: PlayedSounds, other: PlayedSounds, loop: range | None) -> list[_Start]:
    """Where to trade. If either channel then goes on to another instrument, that stays where it is.

    So there's an even number of trades before that. The same goes for the end of the song and what comes after it.
    """
    starts = [*_starts(one, other)]
    crossed = {start: far for start in starts if (far := _crossed(one, other, start))}
    if len(crossed) <= SCRAMBLED * (len(one) + len(other)):
        return []
    # The first sounds of the loop also come after its end.
    first, other_first = (loop and bisect.bisect_left(sounds, loop.start, key=lambda pair: pair[0].start)
                          for sounds in (one, other))
    can_end_traded = loop is None or any((start.one, start.other) == (first, other_first) for start in starts)
    stretches, other_stretches = _stretches(one), _stretches(other)

    def stretch(start: _Start) -> tuple[int, int, bool]:
        is_in_loop = not can_end_traded and start.one >= first
        return stretches[start.one], other_stretches[start.other], is_in_loop

    trades = []
    for (last, other_last, _), group in groupby(crossed, key=stretch):
        crossings = [*group]
        is_end = (last, other_last) == (stretches[-1], other_stretches[-1])
        if len(crossings) % 2 and not (is_end and can_end_traded):
            crossings.remove(min(crossings, key=crossed.get))
        trades += crossings
    return trades


def _starts(one: PlayedSounds, other: PlayedSounds) -> Iterator[_Start]:
    """All sounds that start together."""
    place = 0
    for index, (sound, _) in enumerate(one):
        while place < len(other) and other[place][0].start < sound.start - NEAR:
            place += 1
        if place < len(other) and other[place][0].start <= sound.start + NEAR:
            yield _Start(index, place)


def _stretches(sounds: PlayedSounds) -> list[int]:
    """For each sound, how often the channel has changed its instrument."""
    changes = [0]
    for (_, before), (_, after) in pairwise(sounds):
        changes.append(changes[-1] + (before != after))
    return changes


def _crossed(one: PlayedSounds, other: PlayedSounds, start: _Start) -> int:
    """How far the parts of two channels cross where these sounds start, or 0 if they don't.

    It's how much less the squares of all leaps add up to after a trade, so there's always an end to trading.
    """
    if not (start.one and start.other):
        return 0
    sounds = [*one[start.one - 1:start.one + 1], *other[start.other - 1:start.other + 1]]
    if len({number for _, number in sounds}) > 1 or any(isinstance(sound, Hit) for sound, _ in sounds):
        return 0
    before, after, other_before, other_after = (round(midi(sound.hz)) for sound, _ in sounds)
    return max(0, 2 * (before - other_before) * (other_after - after))
