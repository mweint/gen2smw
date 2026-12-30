"""A SNES instrument, and which one plays each sound of the song."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.brr import Brr
from gen2smw.instruments.envelope import let_go_shares, shares
from gen2smw.instruments.sample import (
    HIGHEST_VOLUME,
    Sample,
    amplification,
    volume_in_one_speaker,
)
from gen2smw.instruments.slides import Slide, volume
from gen2smw.instruments.tremolo import Tremolo, strength
from gen2smw.instruments.tuning import HIT_PITCH, RECORDED_PITCH, WEAKEST, dsp_pitch, vibrato_strength
from gen2smw.reading.song import Sound
from gen2smw.reading.vgm import RATE
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import Speakers

Keys = frozenset[int]  # as in `dsp_pitch`

KEY_ON_DELAY = 0.003  # seconds from the start of a tick until a note starts
SHORT_RING = 0.06  # seconds; you don't hear it if the voice's next sound is too late to cut that off


@dataclass(frozen=True)
class Instrument:
    sample: Sample
    multiplier: int  # what AddmusicK multiplies pitches by, in 256ths
    raised: int  # semitones to write the notes higher; low notes are badly rounded
    has_one_pitch: bool = False  # in this song, so it's written as HIT_PITCH
    keys: Keys = frozenset()  # what its notes are written as, if it's tuned to notes
    audible_samples: float = math.inf  # until it's too quiet to hear; never if it has a loop
    ring: float = 0.0  # seconds it keeps sounding after the game lets it go
    release: int | None = None  # the S-DSP's sustain rate while it rings; None if it goes on as if it's still held
    slides: tuple[Slide, ...] = ()  # of its volume, at the start of each note and later on
    # What the notes have to change its volume by to sound right: decibels, and the seconds after their start
    correction: tuple[tuple[float, float], ...] = ()
    tremolo: Tremolo | None = None
    stops: float = math.inf  # seconds until the game's sound is suddenly gone, though it's held
    vibrato: Vibrato | None = None  # None if no note is long enough for a full turn
    audible_seconds: float = math.inf  # until its envelope is too quiet to hear
    recorded_hz: float = field(default=0.0, compare=False)  # the pitch of the note in its sample
    speakers: Speakers = Speakers.BOTH

    @property
    def volume(self) -> int:
        """Its volume without slides, as in its sample. That's AddmusicK's v if it doesn't have to be amplified."""
        return self.sample.volume if self.speakers == Speakers.BOTH else volume_in_one_speaker(self.sample.volume)

    @property
    def loudest(self) -> float:
        """The highest volume it gets to."""
        return self.volume * max((slide.share for slide in self.slides), default=1)

    @property
    def without_volume(self) -> Instrument:
        """What it has in common with those that only differ in volume. Slides have the volume in them, so none do."""
        return self if self.slides else replace(self, sample=replace(self.sample, volume=0, power=0.0), correction=())

    @property
    def amplification(self) -> int:
        """What $FA$03 adds to its volume, in 256ths, if v can't make it loud enough."""
        return amplification(self.loudest)

    def written_volume(self, volume: float) -> int:
        """AddmusicK's v for a volume, if $FA$03 makes the loudest one possible."""
        return min(round(volume * min(HIGHEST_VOLUME / self.loudest, 1)), HIGHEST_VOLUME)

    def volume_in(self, speakers: Speakers, volume: int) -> int:
        """AddmusicK's v to play it as loud in other speakers as with this v in its own."""
        return min(round(volume * replace(self, speakers=speakers).volume / self.volume), HIGHEST_VOLUME)

    @property
    def power(self) -> float:
        """How loud it is on average, in both speakers together."""
        return self.sample.power if self.speakers == Speakers.BOTH else self.sample.power / 2

    @property
    def counts_ticks(self) -> bool:
        """Whether AddmusicK counts ticks for something in it, so that it depends on the song's tempo."""
        return bool(self.vibrato or self.tremolo or self.slides)

    @property
    def fraction(self) -> int:
        """How far to bend all its notes up with $EE, in 256ths of a semitone: to the middle of its vibrato."""
        return round(self.vibrato.center % 100 * 2.56) if self.vibrato else 0

    def written_key(self, pitch: int) -> int:
        """The semitone to write for a pitch."""
        return (HIT_PITCH if self.has_one_pitch else pitch) + self.raised

    def lasts(self, pitch: float) -> float:
        """Seconds until a note is too quiet to hear."""
        return min(self.audible_samples / self.speed(pitch) / SNES_RATE, self.audible_seconds)

    def ends_after(self, pitch: float) -> float:
        """Seconds until a sample that is cut off while you still hear it ends."""
        if self.sample.loop is not None or self.audible_samples <= len(self.sample.samples):
            return math.inf
        return len(self.sample.samples) / self.speed(pitch) / SNES_RATE

    def speed(self, pitch: float) -> float:
        """How many samples it plays for each one of the S-DSP."""
        return dsp_pitch(self.written_key(round(pitch)), self.multiplier) / RECORDED_PITCH

    def let_go(self, sound: Sound) -> float:
        """The log step of the key off. Without a release, it's when the sound has stopped ringing."""
        return min(sound.end, sound.start + self.stops * RATE) if self.release else self.silent_from(sound)

    def silent_from(self, sound: Sound) -> float:
        """The log step where a sound has stopped ringing. If it has a release, only another note can cut that off."""
        silent = min(sound.end, sound.start + self.stops * RATE) + self.ring * RATE
        return silent if self.release or self.ring <= SHORT_RING else min(silent, sound.cut)

    def envelope(self, count: int, let_go: float) -> np.ndarray:
        """How far the S-DSP turns down each of the first samples of a note, if it's let go after so many seconds."""
        envelope, seconds = self.sample.envelope, np.arange(count) / SNES_RATE
        if self.release:
            share = let_go_shares(envelope, count, let_go, self.release)
        else:
            share = shares(envelope, count) * (seconds <= let_go)
        if self.slides:
            share *= volume(self.slides, seconds)
        if self.correction:
            share *= 10 ** (self.corrected_by(seconds) / 20)
        if self.tremolo:
            share *= strength(self.tremolo, seconds)
        return share

    def corrected_by(self, seconds: np.ndarray) -> np.ndarray:
        """How many decibels its notes have to be louder than usual at some times. None are."""
        if not self.correction:
            return np.zeros(np.shape(seconds))
        times, decibels = zip(*self.correction)
        return np.interp(seconds, times, decibels)

    def vibrato_speed(self, tick: float) -> int:
        """AddmusicK's speed for its vibrato: 256ths of a turn on each tick."""
        return round(256 * self.vibrato.hz * tick)

    def wait(self, tick: float) -> int:
        """Ticks until the vibrato starts.

        AddmusicK starts it one tick too soon, but that only matters if it makes a small vibrato even weaker.
        """
        if not self.vibrato:
            return 0
        ticks = round(self.vibrato.wait / tick)
        early = (self.vibrato.wait + KEY_ON_DELAY - (ticks - 1) * tick) * self.vibrato.hz
        speedup = self.vibrato_speed(tick) / (256 * self.vibrato.hz * tick)
        is_weak = any(vibrato_strength(key, self.multiplier, self.vibrato.cents, early, speedup) < WEAKEST
                      for key in self.keys)
        return ticks + is_weak


PlayedSounds = list[tuple[Sound, int]]  # with their instrument number
Played = dict[int, PlayedSounds]  # by Genesis voice, or by SNES channel after `arrange`


def sample_names(instruments: list[Instrument], names: list[str]) -> list[str]:
    """The name of each instrument's sample. If several share one, it has the name of the first."""
    by_sample: dict[Brr, str] = {}
    return [by_sample.setdefault(instrument.sample.data, name) for instrument, name in zip(instruments, names)]
