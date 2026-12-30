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
        return [WrittenPitch(instrument.written_key(round(event.pitch)), 0)]
    if event.slides_far:
        return [WrittenPitch(instrument.written_key(math.floor(pitch)), round(pitch % 1 * 256))
                for pitch in event.pitches]
    # Small bends all go up from the same note. A lowered instrument sounds a semitone below what is written.
    base = math.ceil(max(event.pitches)) - 1 if event.lowered else math.floor(min(event.pitches))
    key = instrument.written_key(base + event.lowered)
    return [WrittenPitch(key, min(round((pitch - base) * 256), 255)) for pitch in event.pitches]
