"""The steps of all channels in one row, so that one number says where in the song something is."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gen2smw.loops.steps import Step
from gen2smw.score.notation import PHRASE_BARS

Phrase = tuple[int, ...]  # the ids of its steps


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
        known: dict[Step, int] = {}
        # Equal steps have the same id. Comparing ids is a lot faster than comparing steps.
        self.ids = tuple(known.setdefault(step, len(known)) for step in self.steps)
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


def _snapped(ticks: np.ndarray, beat: int) -> np.ndarray:
    """The same ticks, with the first step of each beat put right on it.

    If a note is held into a bar, the phrase there starts with the next note.
    """
    beats = ticks // beat
    return np.where(np.diff(beats, prepend=-1) > 0, beats * beat, ticks)
