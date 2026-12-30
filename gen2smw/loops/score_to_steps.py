"""Turn a score into steps: the notes of each channel, and the rests between them."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

from gen2smw.loops.steps import Step
from gen2smw.score.notation import SIXTEENTH, Event, Score


def score_to_steps(score: Score) -> list[list[Step]]:
    """The notes and rests of every channel."""
    return [_channel_steps(events, score.bar, score.bars) for events in score.channels.values()]


def _channel_steps(events: list[Event], bar: int, bars: int) -> list[Step]:
    """A channel's notes, with rests between them. The song repeats, so the last note comes before the first."""
    steps: list[Step] = []
    tick = 0
    for before, event, after in zip([events[-1], *events], events, [*events[1:], events[0]]):
        steps += _rests(tick, event.start, bar)
        steps.append(_note(before, event, after))
        tick = event.start + event.length
    return [*steps, *_rests(tick, bar * bars, bar)]


def _note(before: Event, event: Event, after: Event) -> Step:
    cost = 1 + (event.instrument != before.instrument) + (event.gate != before.gate) + len(event.slides)
    anywhere = replace(event, start=0)  # so that the same note is equal wherever it is in the song
    return Step(event.length, anywhere, cost, cost,
                bend=event.lowered and not before.lowered, unbend=event.lowered and not after.lowered)


def _rests(start: int, end: int, bar: int) -> Iterator[Step]:
    """Whole bars of rest, and the others split into sixteenths, so that loops can start and end in them."""
    tick = start
    while tick < end:
        on_bar_line = tick % bar == 0
        whole_bar = on_bar_line and end - tick >= bar
        ticks = bar if whole_bar else min(SIXTEENTH - tick % SIXTEENTH, end - tick)
        joins_last = tick > start and not on_bar_line  # a rest on the bar line starts a new line
        yield Step(ticks, None, first_cost=1, later_cost=0 if joins_last else 1)
        tick += ticks
