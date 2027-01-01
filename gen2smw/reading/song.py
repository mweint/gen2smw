"""Read the intro and one complete period, retaining the actual sound of each voice."""

from dataclasses import dataclass, field

import numpy as np

from gen2smw import emulator, progress
from . import drums, fm, square, sn76489 as sn, ym2612 as ym
from .vgm import Command, Log, RATE, SAMPLE, SQUARE, UNHEARD
from .ym2612 import Speakers

Sound = fm.Note | drums.Hit


@dataclass(frozen=True)
class Part:
    source: Sound
    start: int  # relative to the beginning of the music
    audio: np.ndarray = field(compare=False, repr=False)  # mono, up to the next attack

    @property
    def held(self) -> float:
        return (self.source.end - self.source.start) / RATE

    @property
    def pitches(self):
        return self.source.speeds if isinstance(self.source, drums.Hit) else self.source.pitches

    @property
    def sides(self):
        s = self.source
        if isinstance(s, drums.Hit):
            return tuple((s.start + time, side) for time, side in s.sides) or ((s.start, s.speakers),)
        return s.sides


@dataclass(frozen=True)
class Song:
    parts: list[Part]
    drums: tuple[drums.Drum, ...]
    frame: int
    loop: range | None  # log steps from the first sound


def _voice(log, number):
    """Keep the voice's envelopes and DAC timing. Measure one speaker at full strength."""
    def selected():
        for c in log.commands:
            if number in sn.VOICES:
                if c.port == SQUARE and (sn.voice_and_kind(c.register)[0] == number or
                        number == sn.NOISE_VOICE and c.register == sn.register_of(sn.THIRD_SQUARE, sn.PITCH)):
                    yield c
                continue
            if c.port == SQUARE:
                continue
            if c.port == SAMPLE or c.port == 0 and c.register in (ym.DAC, ym.DAC_ON):
                if number == ym.DRUM_VOICE:
                    yield c
            elif c.port == 0 and c.register == ym.KEY:
                if fm.key_voice(c.value) == number:
                    yield c
            elif ym.PANNING <= c.register < ym.PANNING + 3:
                yield c._replace(value=c.value | Speakers.BOTH)
            else:
                yield c
    return emulator.render(Log(tuple(selected()), log.length, speed=log.speed)).mean(axis=1).astype('f')


def _samples(samples, length):
    """libgme silences standing waves. Play their summed levels through the DAC."""
    writes = [Command(0, 0, ym.DAC_ON, 0x80), Command(0, 0, ym.DAC, 128)]
    for hit in samples.hits:
        writes.extend(Command(time, 0, ym.DAC, value) for time, value in zip(hit.times, hit.samples))
        writes.append(Command(hit.end, 0, ym.DAC, 128))
    relative = 0.51  # measured level of one standing wave relative to the DAC
    return emulator.render(Log(tuple(writes), length)).mean(1) * relative * len(samples.voices)


def _period(log, sounds):
    """Some logs repeat the opening before the loop marker. Keep a distinct intro once."""
    period = log.length - log.loop
    slack = log.frame + UNHEARD  # one frame of sequencer jitter and register setup
    def onsets(start):
        # A DAC hit can cover the sixth FM voice when the opening comes around again.
        return [(s.start - start, s.voice, s.patch, s.pitches[0][1], s.volumes[0][1], s.sides[0][1])
                for s in sounds if isinstance(s, fm.Note) and s.voice != ym.DRUM_VOICE and start - UNHEARD <= s.start < start + log.loop - slack]
    a, b = onsets(0), onsets(period)
    same = (bool(a) or not log.loop) and len(a) == len(b) and all(
        abs(x[0] - y[0]) <= slack and x[1:] == y[1:] for x, y in zip(a, b))
    return range(0 if same else log.loop, period if same else log.length)


def read_song(log: Log) -> Song:
    progress.report(None, "Reading the notes")
    kit = drums.read(log)
    sounds = sorted([*fm.read(log), *square.read(log), *kit.hits], key=lambda s: (s.start, s.voice))
    if not sounds:
        raise ValueError("No audible notes or drum hits")
    origin = sounds[0].start
    loop = None
    if log.loop is not None:
        region = _period(log, sounds)
        intro = max(0, region.start - origin)
        loop = range(intro, intro + len(region))
        sounds = [s for s in sounds if s.start < origin + loop.stop - UNHEARD]
    parts = []
    numbers = sorted({s.voice for s in sounds})
    longest = {}
    for s in sounds:
        if isinstance(s, fm.Note) and isinstance(s.patch, ym.Patch):
            longest[s.patch] = max(longest.get(s.patch, 0), (s.end - s.start) / RATE)
    making = sum(map(progress.making, longest.values()))
    for i, number in enumerate(numbers):
        left = (len(numbers) - i) * progress.listening(log.length / RATE) + making
        progress.report(left, "Listening to channel %d of %d", i + 1, len(numbers))
        voice = [s for s in sounds if s.voice == number]
        # Two starts for the same voice on one game beat are sequenced a frame apart.
        # Only the last gets past the attack.
        voice = [s for s, after in zip(voice, [*voice[1:], None])
                 if after is None or after.start - s.start > log.frame + UNHEARD]
        audio = _voice(log, number) if any(isinstance(s, fm.Note) or number == ym.DRUM_VOICE for s in voice) else None
        samples = _samples(kit.square, log.length) if kit.square.voices[:1] == (number,) else None
        for s, end in zip(voice, [*(n.start for n in voice[1:]), log.length]):
            first, last = (round(t * emulator.SNES_RATE / RATE) for t in (s.start, end))
            wave = samples if isinstance(s, drums.Hit) and number in sn.VOICES else audio
            parts.append(Part(s, s.start - origin, wave[first:last]))
    return Song(sorted(parts, key=lambda p: p.start), kit.drums, log.frame, loop)
