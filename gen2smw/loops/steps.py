"""The notes and rests of a channel, and the loops they're folded into."""

from __future__ import annotations

from dataclasses import dataclass, field

from gen2smw.score.notation import Event

PHRASE_BARS = 4  # the most in a phrase, unless it is a whole section
PHRASE_NOTES = 4  # the fewest in a phrase that is played by its number, or one less if it is a whole bar


@dataclass(frozen=True)
class Step:
    """A note, or a rest if there is no event."""

    ticks: int
    event: Event | None
    first_cost: int = field(compare=False)  # what it costs to read at the start of a channel or loop, or after a loop
    later_cost: int = field(compare=False)  # and anywhere else
    bend: bool = False  # whether the tuning is changed before it, so that notes can bend down
    unbend: bool = False  # whether it goes back to normal after it


@dataclass(frozen=True)
class Loop:
    body: Parts
    times: int
    is_double: bool  # [[ ]]
    # Whether the search chose it as a phrase. labels.py decides which loops get a number.
    is_phrase: bool = field(default=False, compare=False)


Parts = tuple[Step | Loop, ...]


def steps_in(parts: Parts) -> list[Step]:
    """All steps, in the order they play."""
    steps: list[Step] = []
    for part in parts:
        steps += steps_in(part.body) * part.times if isinstance(part, Loop) else [part]
    return steps


def events_in(parts: Parts) -> list[Event]:
    """All notes, in the order they play."""
    return [step.event for step in steps_in(parts) if step.event]


def instruments_in(parts: Parts) -> set[int]:
    return {event.instrument for event in events_in(parts)}


def ticks_in(parts: Parts) -> int:
    """How long they are."""
    return sum(step.ticks for step in steps_in(parts))


def common_start(runs: list[tuple[Step, ...]]) -> tuple[Step, ...]:
    """What some runs of steps start with in common, up to the last note."""
    size = 0
    for i, steps in enumerate(zip(*runs)):
        if any(step != steps[0] for step in steps):
            break
        if steps[0].event:
            size = i + 1
    return runs[0][:size]
