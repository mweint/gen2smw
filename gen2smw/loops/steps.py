"""The notes and rests of a channel, and the loops they're folded into."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from gen2smw.score.notation import Event, TempoChange

PHRASE_NOTES = 4  # the fewest in a phrase that is played by its number, or one less if it is a whole bar


@dataclass(frozen=True, eq=False)
class Hold:
    """A note is held over the point where the song loops.

    No two are equal, so it's never in a phrase: AddmusicK lets go of a note at the end of one.
    """

    has_legato: bool  # whether the note at the end of the loop is held, which takes legato
    event: Event  # the whole note


@dataclass(frozen=True)
class Step:
    """A note, or a rest if there is no event.

    A rest with a `hold` is where the note from before goes on. A skip takes no time: it's what a short bar leaves out.
    One with a `tempo` has no ticks. It changes the song's tempo. If no channel has a place for one of those, a note has
    the change in its `tempos`.
    """

    ticks: int
    event: Event | None
    first_cost: int = field(compare=False)  # what it costs to read at the start of a channel or loop, or after a loop
    later_cost: int = field(compare=False)  # and anywhere else
    bend: bool = False  # whether the tuning is changed before it, so that notes can bend down
    unbend: bool = False  # whether it goes back to normal after it
    is_skip: bool = False
    tempo: int | None = None
    tempos: tuple[TempoChange, ...] = ()  # by the ticks into the step
    hold: Hold | None = None

    @property
    def can_move(self) -> bool:
        """Whether AddmusicK's $FA$02 can play it higher or lower. That doesn't change where slides go.

        Notes that can bend down use $FA$02 themselves.
        """
        return not self.hold and (not self.event or not self.event.slides and not self.event.lowered)

    def moved(self, semitones: float) -> Step:
        """The same note, so much higher. A rest stays as it is."""
        return replace(self, event=replace(self.event, pitch=self.event.pitch + semitones)) if self.event else self


@dataclass(frozen=True)
class Loop:
    body: Parts
    times: int
    is_double: bool  # [[ ]]
    moved: int = 0  # how many semitones higher a phrase is played than it's written
    # Whether the search chose it as a phrase. labels.py decides which loops get a number.
    is_phrase: bool = field(default=False, compare=False)


Parts = tuple[Step | Loop, ...]


def steps_in(parts: Parts) -> list[Step]:
    """All steps, in the order they play."""
    steps: list[Step] = []
    for part in parts:
        steps += steps_in(move(part.body, part.moved)) * part.times if isinstance(part, Loop) else [part]
    return steps


def move(parts: Parts, semitones: float) -> Parts:
    """The same parts, so much higher."""
    if not semitones:
        return parts
    return tuple(replace(part, body=move(part.body, semitones)) if isinstance(part, Loop) else part.moved(semitones)
                 for part in parts)


def events_in(parts: Parts) -> list[Event]:
    """All notes, in the order they play."""
    return [step.event for step in steps_in(parts) if step.event]


def loops_in(parts: Parts) -> Iterator[Loop]:
    """All loops, and the ones inside them."""
    for part in parts:
        if isinstance(part, Loop):
            yield part
            yield from loops_in(part.body)


def instruments_in(parts: Parts) -> set[int]:
    return {event.instrument for event in events_in(parts)}


def ticks_in(parts: Parts) -> int:
    """How long they are."""
    return sum(step.ticks for step in steps_in(parts))


def split_at(tick: int, parts: Parts) -> tuple[Parts, Parts]:
    """What comes before a tick, and the rest."""
    size = 0
    while tick > 0:
        tick -= ticks_in((parts[size],))
        size += 1
    return parts[:size], parts[size:]


def common_start(runs: list[tuple[Step, ...]]) -> tuple[Step, ...]:
    """What some runs of steps start with in common, up to the last note."""
    size = 0
    for i, steps in enumerate(zip(*runs)):
        if any(step != steps[0] for step in steps):
            break
        if steps[0].event:
            size = i + 1
    return runs[0][:size]
