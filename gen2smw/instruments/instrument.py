"""A SNES instrument, and which one plays each sound of the song."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.sample import Sample
from gen2smw.instruments.tuning import HIT_PITCH, RECORDED_PITCH, dsp_pitch
from gen2smw.reading.song import Sound


@dataclass(frozen=True)
class Instrument:
    sample: Sample
    multiplier: int  # what AddmusicK multiplies pitches by, in 256ths
    raised: int  # semitones to write the notes higher; low notes are badly rounded
    audible_samples: float = math.inf  # until it's too quiet to hear; never if it has a loop
    ring: float = 0.0  # seconds it keeps sounding after key off
    has_one_pitch: bool = False  # in this song, so it's written as HIT_PITCH
    vibrato: tuple[float, float] | None = None  # Hz, cents; None if no note is long enough for a full turn

    def written_key(self, pitch: int) -> int:
        """The semitone to write for a pitch."""
        return (HIT_PITCH if self.has_one_pitch else pitch) + self.raised

    def lasts(self, pitch: float) -> float:
        """Seconds until a note is too quiet to hear."""
        speed = dsp_pitch(self.written_key(round(pitch)), self.multiplier) / RECORDED_PITCH
        return self.audible_samples / speed / SNES_RATE

    def wait(self, tick: float) -> int:
        """Ticks until the vibrato starts.

        AddmusicK's always starts by going up, so it waits half a turn to keep short notes in tune.
        """
        return round(0.5 / self.vibrato[0] / tick) if self.vibrato else 0


PlayedSounds = list[tuple[Sound, int]]  # with their instrument number
Played = dict[int, PlayedSounds]  # by Genesis voice, or by SNES channel after `arrange`
