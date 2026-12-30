"""The steps of all channels in one row, so that one number says where in the song something is."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gen2smw.loops.steps import Step
from gen2smw.score.notation import PHRASE_BARS

Phrase = tuple[int, ...]  # the ids of its steps
Shape = tuple[int, ...]  # the same for everything that is a phrase, only higher or lower


@dataclass(frozen=True)
class Channel:
    """`ticks` and `snapped` have one entry more than there are steps, for the end."""

    start: int  # its first step's place in the row
    end: int
    steps: tuple[Step, ...]
    ticks: np.ndarray  # when each step starts
    snapped: np.ndarray  # the same, with the first step of each beat put right on it


class SongSteps:
    """A place in the song is an index in `steps`, `ids`, `ticks` and `snapped`."""

    def __init__(self, channels: list[list[Step]], bar: int, beat: int) -> None:
        self.bar = bar
        self.beat = beat
        self.half_bar = bar // 2
        self.four_bars = PHRASE_BARS * bar
        self.steps = tuple(step for steps in channels for step in steps)
        self.later_costs = [step.later_cost for step in self.steps]
        known: dict[Step, int] = {}
        # Equal steps have the same id. Comparing ids is a lot faster than comparing steps.
        self.ids = tuple(known.setdefault(step, len(known)) for step in self.steps)
        self._different = tuple(known)  # steps, by their id
        self._set_shapes()
        self.channels: list[Channel] = []
        self.ticks: list[int] = []
        self.snapped: list[int] = []
        start = 0
        for steps in channels:
            end = start + len(steps)
            ticks = np.cumsum([0, *(step.ticks for step in steps)])
            snapped = _snapped(ticks, beat)
            self.channels.append(Channel(start, end, tuple(steps), ticks, snapped))
            self.ticks += ticks[:-1].tolist()
            self.snapped += snapped[:-1].tolist()
            start = end
        self.snapped.append(0)  # the end of the last channel is a bar line, as for the others

    def _set_shapes(self) -> None:
        """Give each step an id without its pitch, and one that says how much higher it is than the note before."""
        known: dict[tuple[Step, float | None], int] = {}
        before = 0.0
        self._no_pitch: list[int] = []
        self._from_last: list[int] = []
        for step in self.steps:
            pitch = step.event.pitch if step.event else before
            level = step.moved(-pitch)
            self._no_pitch.append(known.setdefault((level, None), len(known)))
            self._from_last.append(known.setdefault((level, pitch - before), len(known)))
            before = pitch
        stuck = np.cumsum([0, *(not step.can_move for step in self.steps)])
        self._stuck_before = stuck.tolist()

    def shape(self, start: int, size: int) -> Shape | None:
        """What is the same if these steps are played higher or lower. None if AddmusicK can't do that."""
        end = start + size
        if self._stuck_before[end] > self._stuck_before[start]:
            return None
        first = next((place for place in range(start, end) if self.steps[place].event), end)
        # Until the first note, nothing depends on what is before these steps.
        return tuple(self._no_pitch[start:first + 1] + self._from_last[first + 1:end])

    def length(self, phrase: Phrase, start: int) -> int:
        """How many ticks a phrase that starts at some step takes."""
        return sum(step.ticks for step in self.steps[start:start + len(phrase)])

    def cost(self, phrase: Phrase, start: int) -> int:
        """What a phrase that starts at some step costs to read after something else."""
        return sum(self.later_costs[start:start + len(phrase)])

    def moved(self, phrase: Phrase, start: int) -> int:
        """How many semitones higher a phrase is at one of its places than it's written."""
        return next((int(step.event.pitch - self._different[number].event.pitch)
                     for number, step in zip(phrase, self.steps[start:start + len(phrase)]) if step.event), 0)


def _snapped(ticks: np.ndarray, beat: int) -> np.ndarray:
    """The same ticks, with the first step of each beat put right on it.

    If a note is held into a bar, the phrase there starts with the next note.
    """
    beats = ticks // beat
    return np.where(np.diff(beats, prepend=-1) > 0, beats * beat, ticks)
