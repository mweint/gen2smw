"""Number the phrases that are played again later."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from itertools import chain

from gen2smw.loops.steps import PHRASE_NOTES, Loop, Parts, events_in


def number_phrases(channels: list[Parts]) -> dict[Parts, str]:
    """A label for each phrase, by the channel that has it first: 00, 01, 02 in channel 0, 10, 11, 12 in channel 1."""
    phrases = [[loop.body for loop in _loops_in(parts) if _can_have_label(loop)] for parts in channels]
    times = Counter(chain.from_iterable(phrases))
    new_in_channel: list[list[Parts]] = []
    seen: set[Parts] = set()
    for bodies in phrases:
        new = [body for body in dict.fromkeys(bodies) if times[body] > 1 and body not in seen]
        new_in_channel.append(new)
        seen.update(new)
    digits = 1 if max(map(len, new_in_channel)) <= 10 else 2
    labels: dict[Parts, str] = {}
    for channel, bodies in enumerate(new_in_channel):
        for number, body in enumerate(bodies):
            labels[body] = f"{channel}{number:0{digits}}"
    return labels


def _loops_in(parts: Parts) -> Iterator[Loop]:
    for part in parts:
        if isinstance(part, Loop):
            yield part
            yield from _loops_in(part.body)


def _can_have_label(loop: Loop) -> bool:
    """Whether a loop can be played by a number. A [[ ]] can't, and it isn't worth it for only a few notes."""
    return not loop.is_double and (loop.is_phrase or len(events_in(loop.body)) >= PHRASE_NOTES)
