"""The song as notes on a beat."""

from __future__ import annotations

from dataclasses import dataclass

# Note lengths, in ticks
SIXTEENTH = 12
THIRTY_SECOND = SIXTEENTH // 2
SIXTY_FOURTH = SIXTEENTH // 4
LONGEST_NOTE = 96  # AddmusicK splits long notes into parts of this length

SETTLE = 2  # ticks between slides; AddmusicK crashes on a $DD after a one-tick tie
FULL_GATE = 7  # the gate of a note that isn't cut short
SLOWEST_TICK = 256 / 500  # seconds, at tempo 0; tempo 1 is twice as fast, tempo 2 three times, and so on


@dataclass(frozen=True, order=True)
class Slide:
    """A change of pitch within a note."""

    at: int  # ticks into the note
    ticks: int  # how long it takes; 0 is a small step within a semitone
    pitch: float  # the semitone it goes to
    early: bool = False  # whether a small step comes so long before the vibrato that it would be heard too late


@dataclass(frozen=True)
class Event:
    """A note. Times are in ticks."""

    start: int
    length: int
    gate: int  # AddmusicK's q: how much of the length sounds
    instrument: int
    pitch: float = 0.0  # semitone
    slides: tuple[Slide, ...] = ()
    lowered: bool = False  # whether it's in a channel where its instrument bends down

    @property
    def pitches(self) -> list[float]:
        """In semitones: where it starts, and where each slide goes."""
        return [self.pitch, *(slide.pitch for slide in self.slides)]

    @property
    def slides_far(self) -> bool:
        """Whether it slides over whole semitones."""
        return any(slide.ticks for slide in self.slides)


@dataclass(frozen=True)
class Score:
    bar: int  # ticks
    bars: int
    tempo: int
    channels: dict[int, list[Event]]

    @property
    def tick(self) -> float:
        """In seconds."""
        return SLOWEST_TICK / (self.tempo + 1)
