"""Turn a score into steps: the notes of each channel, and the rests between them."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import replace
from itertools import accumulate
from typing import NamedTuple

from gen2smw.loops.steps import Hold, Step
from gen2smw.score.lengths import key_off
from gen2smw.score.notation import SIXTEENTH, Event, Score, TempoChange, next_free_tick


class _Section(NamedTuple):
    """A channel's intro or its loop, or all of it if the song ends."""

    ticks: range
    seam: int  # the tick where a note that is longer goes on at the loop's start
    events: list[Event]
    before: list[Event]  # what the channel can have played last when it starts
    after: Event | None  # what it plays next
    is_tuned: bool  # whether the tuning can be the normal one when it starts
    hold: Hold | None = None  # whether a note is held into the loop
    held: int = 0  # for how many ticks, if this is the loop


class _Place(NamedTuple):
    """Where a channel can have a change of the tempo."""

    cost: float  # 0 between two steps, a bit more in a rest, and the most in a note that would sound longer
    channel: int
    step: int  # the number of the one that it comes before, or in
    ticks: int  # how far into that


def score_to_steps(score: Score) -> list[list[Step]]:
    """The notes and rests of every channel. If there's an intro, it's apart from the loop, so no phrase is in both."""
    by_channel = [_sections(score, events) for events in score.channels.values()]
    # All channels go through the intro, and then all through the loop.
    by_section = [_with_tempos([_section_steps(section, score) for section in sections], sections[0].ticks, score)
                  for sections in zip(*by_channel)]
    return [steps for sections in zip(*by_section) for steps in sections]


def _with_tempos(channels: list[list[Step]], during: range, score: Score) -> list[list[Step]]:
    """What the channels play in some ticks, with the changes of the song's tempo.

    A change comes before a note or a rest, in the first channel that has one there. If one channel can have all of
    them, it does. If none has one there, the change is in a rest, or in a note that sounds as long as before with it.
    """
    changes = [change for change in score.tempo_changes if change.tick in during]
    places = [[_place(change, number, steps, during.start, score) for number, steps in enumerate(channels)]
              for change in changes]
    able_to_all = [number for number in range(len(channels)) if all(able[number].cost == 0 for able in places)]
    out = [list(steps) for steps in channels]
    for change, able in zip(reversed(changes), reversed(places)):
        _, number, index, ticks = able[able_to_all[0]] if able_to_all else min(able)
        step, tempo = out[number][index], Step(0, None, 1, 1, tempo=change.tempo)
        if ticks == 0:
            new = [tempo, step]
        elif step.event or step.hold:
            new = [replace(step, tempos=(TempoChange(ticks, change.tempo), *step.tempos))]
        else:
            new = [replace(step, ticks=ticks), tempo, replace(step, ticks=step.ticks - ticks)]
        out[number][index:index + 1] = new
    return out


def _place(change: TempoChange, channel: int, steps: list[Step], start: int, score: Score) -> _Place:
    """Where a channel can have a change. Its steps begin at the tick `start`."""
    starts = [*accumulate((step.ticks for step in steps[:-1]), initial=start)]
    index = bisect_right(starts, change.tick) - 1
    if starts[index] == change.tick:
        return _Place(0, channel, index, 0)
    if steps[index].is_skip:
        index -= 1  # the note before is held over it
    step, ticks = steps[index], score.ticks_between(starts[index], change.tick)
    event = step.event or step.hold and step.hold.event
    if not event:
        return _Place(0.5, channel, index, ticks)
    begin = 0 if step.event else event.length - step.ticks
    tie = _tie(event, begin + ticks)
    cost = 1 + _sounds_longer(event, tie) if tie < begin + step.ticks else math.inf
    return _Place(cost, channel, index, tie - begin)


def _tie(event: Event, tick: int) -> int:
    """Where a note can be tied for a change of the tempo: where its vibrato changes with that, or as soon as it can."""
    ties = (*event.changes, *(change.tick for change in event.tempos))
    in_tempos = (change.tick for change in event.tempos if change.tick >= tick)
    return next(in_tempos, next_free_tick(tick, event.slides, ties))


def _sounds_longer(event: Event, tie: int) -> int:
    """How many ticks longer a note sounds with one more tie. The gate only counts after the last one."""
    last = max([0, *(slide.at for slide in event.slides), *event.changes, *(change.tick for change in event.tempos)])
    return max(tie + key_off(event.length - tie, event.gate) - last - key_off(event.length - last, event.gate), 0)


def _sections(score: Score, events: list[Event]) -> list[_Section]:
    end = score.bar * score.bars
    # If all notes bend down, the channel changes the tuning before the first one.
    is_tuned = not all(event.lowered for event in events)
    if score.loop is None:
        return [_Section(range(end), end, events, [], None, is_tuned)]
    intro = [event for event in events if event.start < score.loop]
    looped = events[len(intro):]
    first = looped[0] if looped else None
    from_intro = max((event.length - score.ticks_between(event.start, score.loop) for event in intro[-1:]), default=0)
    from_end = max((event.length - score.ticks_between(event.start, score.end) for event in looped[-1:]), default=0)
    held = max(from_intro, from_end, 0)
    hold = Hold(from_end > 0, looped[-1] if from_end > 0 else intro[-1]) if held else None
    loop = _Section(range(score.loop, end), score.end, looped, [*intro[-1:], *looped[-1:]], first, is_tuned, hold, held)
    # The intro has a hold of its own. With the loop's, the last notes of both would be equal and could share a phrase.
    in_intro = replace(hold) if hold else None
    return [_Section(range(score.loop), score.loop, intro, [], first, is_tuned, in_intro), loop] if score.loop else [loop]


def _section_steps(section: _Section, score: Score) -> list[Step]:
    """The notes, with rests between them."""
    first = next((skip.stop for skip in score.skips if skip.start == section.ticks.start), section.ticks.start)
    steps = [*_silence(section.ticks.start, first, score)]
    if section.held:
        unbend = section.hold.event.lowered and section.after is not None and not section.after.lowered
        steps.append(Step(section.held, None, first_cost=1, later_cost=1, unbend=unbend, hold=section.hold))
    tick, before, is_tuned, rest = first + section.held, section.before, section.is_tuned, 0
    for event, after in zip(section.events, [*section.events[1:], section.after]):
        ticks = min(event.length, score.ticks_between(event.start, section.seam))
        steps += _silence(tick, event.start, score, rest)
        cost = _cost(event, before)
        # Without its start, the same note is equal wherever it is in the song.
        steps.append(Step(ticks, replace(event, start=0), cost, cost, bend=event.lowered and is_tuned,
                          unbend=event.lowered and after is not None and not after.lowered,
                          hold=section.hold if ticks < event.length else None))
        tick, before, is_tuned, rest = event.start + ticks, [event], not event.lowered, event.rest
    return [*steps, *_silence(tick, section.ticks.stop, score, rest)]


def _cost(event: Event, before: list[Event]) -> int:
    """How much there is to read. What one of the notes `before` has too isn't written again."""
    new_instrument = any(event.instrument != other.instrument for other in before)
    new_gate = any(event.gate != other.gate for other in before)
    new_volume = any(event.instrument == other.instrument and event.volume != other.volume_after for other in before)
    in_note = len(event.slides) + len(event.vibrato_changes) + len(event.swells) + len(event.sides)
    return 1 + new_instrument + new_gate + new_volume + in_note


def _silence(start: int, end: int, score: Score, first: int = 0) -> Iterator[Step]:
    """Rests, and the skips between them. A note that is held over a skip comes before it.

    The `first` rest has at least so many ticks, even if there is a bar line in it.
    """
    for skip in score.skips:
        if start < skip.stop <= end:
            yield from _rests(start, skip.start, score.bar, first)
            yield Step(len(skip), None, first_cost=0, later_cost=0, is_skip=True)
            start, first = max(start, skip.start) + len(skip), 0
    yield from _rests(start, end, score.bar, first)


def _rests(start: int, end: int, bar: int, first: int) -> Iterator[Step]:
    """Whole bars of rest, and the others split into sixteenths, so that loops can start and end in them."""
    tick = start
    if first and start < end:
        tick += min(first, end - start)
        yield Step(tick - start, None, first_cost=1, later_cost=1)
    while tick < end:
        on_bar_line = tick % bar == 0
        whole_bar = on_bar_line and end - tick >= bar
        ticks = bar if whole_bar else min(SIXTEENTH - tick % SIXTEENTH, end - tick)
        joins_last = tick > start and not on_bar_line  # a rest on the bar line starts a new line
        yield Step(ticks, None, first_cost=1, later_cost=0 if joins_last else 1)
        tick += ticks
