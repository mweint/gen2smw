"""Work out which note to write for a pitch, and how far to bend it from there."""

from __future__ import annotations

import math
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument
from gen2smw.score.notation import Event

LETTERS = ["c", "c+", "d", "d+", "e", "f", "f+", "g", "g+", "a", "a+", "b"]


class WrittenPitch(NamedTuple):
    key: int  # semitone; 60 is o4 c
    fraction: int  # how far to bend it up with $EE, in 256ths of a semitone

    @property
    def octave(self) -> int:
        return self.key // 12 - 1

    @property
    def letter(self) -> str:
        return LETTERS[self.key % 12]


def written_pitches(event: Event, instrument: Instrument) -> list[WrittenPitch]:
    """The pitch that a note starts on, and the one that each of its slides goes to."""
    if instrument.has_one_pitch:
        semitones_up = math.floor(instrument.vibrato.center / 100) if instrument.vibrato else 0
        return [WrittenPitch(instrument.written_key(round(event.pitch)) + semitones_up, instrument.fraction)]
    if event.slides_far:
        return [WrittenPitch(instrument.written_key(math.floor(pitch)), round(pitch % 1 * 256))
                for pitch in event.pitches]
    # Small bends all go up from the same note. A lowered instrument sounds a semitone below what is written.
    base = math.ceil(max(event.pitches)) - 1 if event.lowered else math.floor(min(event.pitches))
    # But a $DD goes to the note that is written, and it stays there.
    until_early = next((count for count, slide in enumerate(event.slides, 1) if slide.early), len(event.pitches))
    return [WrittenPitch(instrument.written_key(base) + (event.lowered and count < until_early),
                         min(round((pitch - base) * 256), 255)) for count, pitch in enumerate(event.pitches)]
