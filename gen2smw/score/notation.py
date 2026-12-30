"""The song as notes on a beat."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from gen2smw.reading.ym2612 import Speakers

# Note lengths, in ticks
SIXTEENTH = 12
QUARTER = 4 * SIXTEENTH
THIRTY_SECOND = SIXTEENTH // 2
SIXTY_FOURTH = SIXTEENTH // 4
LONGEST_NOTE = 96  # AddmusicK splits long notes into parts of this length
LONGEST_SLIDE = LONGEST_WAIT = 255  # what fits in a $DD and a $DE

PHRASE_BARS = 4  # the most in a phrase, unless it is a whole section
SETTLE = 2  # ticks between slides, if AddmusicK reads the first one in time
FULL_GATE = 7  # the gate of a note that isn't cut short
SLOWEST_TICK = 256 / 500  # seconds, at tempo 0; tempo 1 is twice as fast, tempo 2 three times, and so on


@dataclass(frozen=True, order=True)
class Slide:
    """A change of pitch within a note."""

    at: int  # ticks into the note
    ticks: int  # how long it takes; 0 is a small step within a semitone
    pitch: float  # the semitone it goes to
    early: bool = False  # whether a small step comes so long before the vibrato that it would be heard too late

    @property
    def has_command(self) -> bool:
        """Whether it's written with $DD. Another small step only needs $EE."""
        return self.ticks > 0 or self.early


@dataclass(frozen=True, order=True)
class VibratoChange:
    """A vibrato that starts within a note, or takes the place of another one."""

    at: int  # ticks into the note
    hz: float
    cents: float  # 0 if it only stops


@dataclass(frozen=True, order=True)
class Swell:
    """A change of volume within a note."""

    at: int  # ticks into the note
    ticks: int  # how long it takes, or 0 if it's there at once
    volume: int  # AddmusicK's v that it goes to


@dataclass(frozen=True, order=True)
class SideChange:
    """Other speakers for the rest of a note."""

    at: int  # ticks into the note
    speakers: Speakers


def ticks_to_settle(slides: tuple[Slide, ...], changes: tuple[VibratoChange, ...] = ()) -> int:
    """The fewest ticks from the last of a note's slides to the next command, or to the end of the note.

    AddmusicK reads a $DD while its tie plays, but not on the first tick, nor while the slide before still goes on.
    If the tie ends before that, AddmusicK crashes.
    """
    late = 0
    for slide, after in pairwise(slides):
        late = ticks_late(slide, late, after.at, changes)
    return SETTLE + late


def ticks_late(before: Slide, late: int, at: int, changes: tuple[VibratoChange, ...] = ()) -> int:
    """How late AddmusicK reads a slide that comes `at` some tick, if it was `late` for the one before.

    A slide stands still on the first tick of every tie, so it takes a tick longer for each one that starts before
    it's over.
    """
    ticks, over = at - before.at, 1 + late + max(before.ticks, before.early)
    ties = {*range(LONGEST_NOTE, ticks, LONGEST_NOTE), ticks, *(change.at - before.at for change in changes)}
    for tie in sorted(tie for tie in ties if 0 < tie <= ticks):
        over += tie < over
    return max(over - ticks - 1, 0)


@dataclass(frozen=True, order=True)
class TempoChange:
    """AddmusicK's t in the middle of a song."""

    tick: int
    tempo: int


def tick_seconds(tempo: int) -> float:
    """How long a tick is in some tempo."""
    return SLOWEST_TICK / (tempo + 1)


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
    vibrato: VibratoChange | None = None  # one that it waits for, instead of its instrument's
    vibrato_changes: tuple[VibratoChange, ...] = ()  # after its first vibrato has started
    tempo: int | None = None  # that it's played in, if it has vibrato and the song changes its tempo
    volume: int | None = None  # AddmusicK's v at the start, if not all notes of its instrument have the same
    swells: tuple[Swell, ...] = ()
    sides: tuple[SideChange, ...] = ()

    @property
    def pitches(self) -> list[float]:
        """In semitones: where it starts, and where each slide goes."""
        return [self.pitch, *(slide.pitch for slide in self.slides)]

    @property
    def slides_far(self) -> bool:
        """Whether it slides over whole semitones."""
        return any(slide.ticks for slide in self.slides)

    @property
    def changes(self) -> list[int]:
        """The ticks into it where its vibrato, its volume or its speakers change, in order."""
        return sorted({change.at for change in (*self.vibrato_changes, *self.swells, *self.sides) if change.at})

    @property
    def volume_after(self) -> int | None:
        """AddmusicK's v at the end of it."""
        return self.swells[-1].volume if self.swells else self.volume


@dataclass(frozen=True)
class Score:
    """Ticks are counted as if all bars were full. `skips` has the ones that short bars leave out, first to last."""

    bar: int  # ticks
    beat: int  # ticks; a dotted quarter in 12/8
    bars: int
    tempo: int  # the first one
    channels: dict[int, list[Event]]
    skips: tuple[range, ...] = ()
    loop: int | None = 0  # the tick it loops back to, or None if it ends
    tempo_changes: tuple[TempoChange, ...] = ()

    @property
    def end(self) -> int:
        """The tick after the last one that is played. If the song loops, a longer note goes on at the loop's start."""
        last = self.bar * self.bars
        return self.skips[-1].start if self.skips and self.skips[-1].stop == last else last

    @property
    def seconds(self) -> float:
        """How long it takes to play once."""
        return self.seconds_until(self.bar * self.bars)

    def seconds_until(self, tick: int) -> float:
        """How long it takes to get to a tick."""
        changes = [TempoChange(0, self.tempo), *(change for change in self.tempo_changes if change.tick < tick)]
        ends = [*(change.tick for change in changes[1:]), tick]
        return sum((end - change.tick - sum(len(skip) for skip in self.skips if change.tick <= skip.start < end))
                   * tick_seconds(change.tempo) for change, end in zip(changes, ends))

    def tempo_at(self, tick: int) -> int:
        return next((change.tempo for change in reversed(self.tempo_changes) if change.tick <= tick), self.tempo)

    @property
    def tick(self) -> float:
        """In seconds, in the first tempo."""
        return tick_seconds(self.tempo)
