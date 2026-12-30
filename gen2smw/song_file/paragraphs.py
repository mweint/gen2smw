"""Find where the empty lines go in the channels: after every four bars, except around a phrase that goes across that.

A phrase shows by its rhythm. All channels go on with theirs in its bars, and most of them change it at both ends.
"""

from __future__ import annotations

from itertools import pairwise
from statistics import mean

from gen2smw.score.notation import PHRASE_BARS, Score

SHORTEST = 3  # bars; a rhythm that is only played twice isn't a phrase yet
GOES_ON, IS_NEW = 0.25, 0.7  # at most and at least how many channels change their rhythm within a phrase and at its ends

_Rhythms = list[tuple[tuple[int, int], ...]]  # when each note of a bar starts and its instrument, for every channel


def paragraphs(score: Score, start: int, end: int) -> list[int]:
    """The ticks where a paragraph starts between two others, counted from the first one."""
    changes = _changes([_rhythms(score, tick) for tick in range(start, end, score.bar)])
    usual = [*range(0, len(changes), PHRASE_BARS)]
    bars = [0]
    while bars[-1] + PHRASE_BARS < len(changes):
        bars += _phrase_across(changes, bars[-1], bars[-1] + PHRASE_BARS) or [bars[-1] + PHRASE_BARS]
    is_clearer = bars != usual and mean(changes[bar] for bar in bars[1:]) > mean(changes[bar] for bar in usual[1:])
    return [bar * score.bar for bar in (bars if is_clearer else usual)]


def _rhythms(score: Score, bar_start: int) -> _Rhythms:
    return [tuple((event.start - bar_start, event.instrument) for event in events
                  if bar_start <= event.start < bar_start + score.bar) for events in score.channels.values()]


def _changes(bars: list[_Rhythms]) -> list[float]:
    """The share of the channels that change their rhythm where each bar starts, of those that play something."""
    changes = [1.0]
    for before, after in pairwise(bars):
        playing = [pair for pair in zip(before, after) if any(pair)]
        changes.append(sum(one != other for one, other in playing) / max(len(playing), 1))
    return changes


def _phrase_across(changes: list[float], after: int, bar: int) -> list[int]:
    """The first bar of a phrase that goes on in this one, and the bar after its last, if that isn't the song's end.

    The phrase has to start later than the bar `after`.
    """
    first, last = bar, bar + 1
    while first > after and changes[first] <= GOES_ON:
        first -= 1
    while last < len(changes) and changes[last] <= GOES_ON:
        last += 1
    is_phrase = after < first < bar and SHORTEST <= last - first <= PHRASE_BARS
    if not is_phrase or min(changes[first], *changes[last:last + 1]) < IS_NEW:
        return []
    return [first, last] if last < len(changes) else [first]
