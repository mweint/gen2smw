"""Cut one full loop of the song out of its log."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from porting.genesis import chip, drums, notes
from porting.genesis.drums import Hit
from porting.genesis.notes import DRUM_VOICE, Note
from porting.genesis.vgm import FRAME, RATE, UNHEARD, Log

SLACK = 0.02  # seconds two passes may differ in timing
DRUMS_IN = 0.25  # seconds the drums may be missing at the very start

Voices = dict[int, list[Note | Hit]]  # the drum voice has both notes and hits


@dataclass(frozen=True)
class Performance:
    """One loop of a song. Times count from its start."""

    seconds: float
    voices: Voices
    drums: tuple[bytes, ...]
    drum_rate: float  # Hz
    trades: tuple[tuple[int, int, int], ...] = ()  # when two voices traded places, and which ones

    @cached_property
    def tuning(self) -> float:
        """Semitones above concert pitch."""
        pitches = [notes.midi(s.hz) for sounds in self.voices.values() for s in sounds if isinstance(s, Note)]
        return float(np.angle(np.exp(2j * np.pi * np.array(pitches)).mean()) / 2 / np.pi) if pitches else 0.0


def one_pass(log: Log) -> Performance:
    """The song as it sounds from the second loop on, with the end still ringing into the start."""
    if log.loop is None:
        raise ValueError("the song doesn't loop, which isn't supported")
    period = log.length - log.loop
    seam = log.loop - UNHEARD  # notes on the loop point can be logged just before it
    repeat = [(time + period, *what) for time, *what in log.commands if time >= seam]
    commands = tuple(sorted((*log.commands, *repeat), key=lambda command: command[0]))
    every_note = [n for n in notes.read(replace(log, commands=commands, length=log.length + period))
                  if n.end - n.start >= UNHEARD or chip.rings(n)]
    drum = drums.read(log)
    hits = [*drum.hits, *(replace(h, start=h.start + period, end=h.end + period) for h in drum.hits if h.start >= seam)]
    if not _starts_alike(every_note, hits, log.loop, period):
        raise ValueError(f"the song loops to {log.loop / RATE:.2f} s, not to its start: intros aren't supported")

    begin = period - UNHEARD
    voices: Voices = {}
    for sound in sorted((*every_note, *hits), key=lambda s: s.start):
        if begin <= sound.start < begin + period:
            voice = DRUM_VOICE if isinstance(sound, Hit) else sound.voice
            voices.setdefault(voice, []).append(_moved(sound, -period))
    voices = {voice: _heard(sounds) for voice, sounds in voices.items()}
    return Performance(period / RATE, dict(sorted(voices.items())), drum.sounds, drum.rate)


def _heard(sounds: list[Note | Hit]) -> list[Note | Hit]:
    """If a voice gets two sounds on one beat, the game starts them a frame apart and only the last one counts."""
    return [sound for sound, after in zip(sounds, [*sounds[1:], None])
            if not after or after.start - sound.start > FRAME + UNHEARD]


def _moved(sound: Note | Hit, steps: int) -> Note | Hit:
    moved = replace(sound, start=sound.start + steps, end=sound.end + steps)
    if isinstance(sound, Note):
        moved = replace(moved, pitches=tuple((time + steps, hz) for time, hz in sound.pitches))
    return moved


def _starts_alike(every_note: list[Note], hits: list[Hit], loop: int, period: int) -> bool:
    """Whether the song loops back to its start, not to somewhere after an intro."""
    slack = SLACK * RATE

    def lacks(some: list[tuple], others: list[tuple]) -> list[tuple]:
        return [(time, *what) for time, *what in some
                if not any(what == same and abs(time - at) < slack for at, *same in others)]

    def between(sounds: list, start: int) -> list:
        return [s for s in sounds if start - UNHEARD <= s.start < start + loop - slack]

    def played(start: int) -> list[tuple]:
        return [(n.start - start, n.voice, round(notes.midi(n.hz)), n.patch, n.level)
                for n in between(every_note, start) if n.voice != DRUM_VOICE]  # drums can cover those

    def struck(start: int) -> list[tuple]:
        return [(h.start - start, h.drum) for h in between(hits, start)]

    return not (lacks(played(0), played(period)) or lacks(played(period), played(0)) or lacks(struck(0), struck(period))
                or any(time > DRUMS_IN * RATE for time, _ in lacks(struck(period), struck(0))))
