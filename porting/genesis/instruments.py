"""Make a SNES instrument for every FM patch and drum in the song.

Each patch is recorded from the emulated chip at a pitch the song uses. Every sample is
stored at full strength; the instrument's volume brings it back to how loud it is in the game.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from porting.genesis import samples, vgm
from porting.genesis.chip import RATE, render_note
from porting.genesis.drums import Hit
from porting.genesis.notes import Note, Patch, midi
from porting.genesis.performance import Performance
from porting.genesis.samples import FRAME, Sample

LOWEST, HIGHEST = 24, 93  # AddmusicK's range, o1 c to o6 a
# From AddmusicK's main.asm
PITCH_TABLE = (0x85F, 0x8DE, 0x965, 0x9F4, 0xA8C, 0xB2C, 0xBD6, 0xC8B, 0xD4A, 0xE14, 0xEEA, 0xFCD)
HIT_PITCH = 60  # o4 c, used for drums and one-note instruments
TUNED = 6  # cents; if a note is further off, write the instrument an octave higher

SILENT, LOUD = -36, -20  # dB below peak: gone, and still loud enough to need a loop
GONE = -25  # dB below peak: too quiet to hear under the rest of the song
SPREAD = 18  # semitones per sample; pitching one further up makes it fade too fast
DRUM_LEVEL = 0.45  # volume of a full-scale drum in the emulator (measured)


@dataclass(frozen=True)
class Instrument:
    sample: Sample
    tuning: int  # AddmusicK's pitch multiplier, in 256ths
    raised: int  # semitones to write the notes higher; low notes are badly rounded
    fades: float = math.inf  # samples until it's GONE; never if it has a loop
    ring: float = 0.0  # seconds it keeps sounding after key off
    pitch: int | None = None  # set if the song only plays one
    vibrato: tuple[float, float] | None = None  # Hz, cents; None if no note is long enough for a full turn

    def lasts(self, pitch: float) -> float:
        """Seconds until a note is GONE."""
        key = round(pitch) if self.pitch is None else HIT_PITCH
        return self.fades * 4096 / register(key + self.raised, self.tuning) / RATE

    def wait(self, tick: float) -> int:
        """Ticks until the vibrato starts.

        AddmusicK's always starts by going up, so it waits half a turn to keep short notes in tune.
        """
        return round(0.5 / self.vibrato[0] / tick) if self.vibrato else 0


@dataclass(frozen=True)
class Kind:
    """What gets its own instrument: a drum, or a patch at one volume, vibrato and pitch range."""

    drum: int | None = None
    patch: Patch | None = None
    level: int = 0
    vibrato: tuple[float, float] | None = None
    low: int = 0


Played = dict[int, list[tuple[Note | Hit, int]]]  # each voice's sounds, with their instrument number


def make(performance: Performance, gain: float, top: float) -> tuple[list[Instrument], Played]:
    """Make the instruments, in the order the song uses them.

    `gain` turns the original up or down, and `top` is the highest frequency to keep.
    """
    tune = performance.tuning
    everything = sorted((s for sounds in performance.voices.values() for s in sounds), key=lambda s: s.start)
    lows = _ranges([s for s in everything if isinstance(s, Note)], tune)

    def kind(sound: Note | Hit) -> Kind:
        if isinstance(sound, Hit):
            return Kind(drum=sound.drum)
        low = max(low for low in lows[sound.patch] if low <= _semitone(sound, tune))
        return Kind(None, sound.patch, sound.level, sound.vibrato, low)

    uses: dict[Kind, list[Note | Hit]] = {}
    for sound in everything:
        uses.setdefault(kind(sound), []).append(sound)

    def instrument(kind: Kind) -> Instrument:
        if kind.patch:
            return _fm(uses[kind], tune, gain, top)
        return _drum(performance.drums[kind.drum], performance.drum_rate, gain, top)

    made = [instrument(kind) for kind in uses]
    number = {kind: i for i, kind in enumerate(uses)}
    return made, {voice: [(s, number[kind(s)]) for s in sounds] for voice, sounds in performance.voices.items()}


def register(pitch: int, tuning: np.ndarray | int) -> np.ndarray | int:
    """The pitch AddmusicK sends to the S-DSP, including its rounding."""
    octave, step = divmod(pitch - LOWEST, 12)
    return (2 * PITCH_TABLE[step] >> 6 - octave) * tuning >> 8


def _semitone(note: Note, tune: float) -> int:
    return round(midi(note.hz) - tune)


def _middle(notes: list[Note]) -> Note:
    """The note with the median pitch."""
    return sorted(notes, key=lambda n: n.hz)[len(notes) // 2]


def _lengths(notes: list[Note]) -> list[float]:
    """In seconds."""
    return [(n.end - n.start) / vgm.RATE for n in notes]


def _ranges(notes: list[Note], tune: float) -> dict[Patch, list[int]]:
    """Where each patch's pitch ranges start. Only patches that fade out need more than one."""
    by_patch: dict[Patch, list[Note]] = {}
    for note in notes:
        by_patch.setdefault(note.patch, []).append(note)
    out = {}
    for patch, mine in by_patch.items():
        pitches = [_semitone(n, tune) for n in mine]
        low, count, parts = min(pitches), max(pitches) - min(pitches) + 1, 1
        if count > SPREAD + 1 and not _held(_level(render_note(_middle(mine), 1.0, 1.3)), max(_lengths(mine))):
            parts = math.ceil(count / SPREAD)
        out[patch] = [low + count * i // parts for i in range(parts)]
    return out


def _level(wave: np.ndarray) -> np.ndarray:
    """Volume in dB per FRAME."""
    size = round(FRAME * RATE)
    power = np.convolve(wave ** 2, np.ones(2 * size) / (2 * size), "same")[size // 2::size]
    return 10 * np.log10(power + 1e-12)


def _held(level: np.ndarray, seconds: float) -> bool:
    """Whether it needs a loop."""
    return seconds > samples.LOOP_STARTS[0] + 0.05 and level[round(seconds / FRAME)] > level.max() + LOUD


def _ring(note: Note, held: float) -> float:
    """Seconds until a released note is 12 dB down."""
    held = max(held, 0.05)
    level = _level(render_note(note, held, held + 0.3))[round(held / FRAME) - 1:]
    return float(np.argmax(level < level[0] - 12)) * FRAME


def _fades(level: np.ndarray, sample: Sample) -> float:
    """How many samples it takes to be GONE."""
    return (np.flatnonzero(level > level.max() + GONE)[-1] + 1) * FRAME * sample.rate


def _fm(notes: list[Note], tune: float, gain: float, top: float) -> Instrument:
    note, lengths = _middle(notes), _lengths(notes)
    longest = min(max(lengths), 0.99)
    vibrato = note.vibrato if note.vibrato and longest >= 1 / note.vibrato[0] else None
    note = replace(note, patch=replace(note.patch, vibrato=0))  # AddmusicK adds it
    wave = render_note(note, 1.0, 1.3)
    level, ring = _level(wave), _ring(note, float(np.median(lengths)))
    if _held(level, longest):
        sample, fades = samples.looped(wave, note.hz, longest, top, gain), math.inf
    else:
        gone = np.flatnonzero(level > level.max() + SILENT)[-1] * FRAME
        highest = max(n.hz for n in notes) / note.hz  # uses up the sample fastest
        sample = samples.whole(wave, min(gone, (longest + ring) * highest), top, gain)
        fades = _fades(level, sample)

    pitches = Counter(_semitone(n, tune) for n in notes)
    if len(pitches) == 1 and all(len(n.pitches) == 1 for n in notes):
        tuning, raised = _tuned(sample.rate, Counter([HIT_PITCH]), {HIT_PITCH: 1.0}, HIT_PITCH)
        return Instrument(sample, tuning, raised, fades, ring, next(iter(pitches)), vibrato)
    ratios = {p: 440 * 2 ** ((p + tune - 69) / 12) / note.hz for p in pitches}
    highest = math.ceil(max(midi(hz) for n in notes for _, hz in n.pitches) - tune)
    tuning, raised = _tuned(sample.rate, pitches, ratios, highest)
    return Instrument(sample, tuning, raised, fades, ring, None, vibrato)


def _drum(sound: bytes, rate: float, gain: float, top: float) -> Instrument:
    """The Genesis doesn't smooth its samples, which is what makes the drums bright."""
    held = np.arange(int(len(sound) / rate * RATE)) * rate / RATE
    wave = (np.frombuffer(sound, np.uint8)[held.astype(int)] / 128 - 1) * DRUM_LEVEL
    sample = samples.whole(wave, len(wave) / RATE, min(top, 0.8 * rate), gain)
    tuning, raised = _tuned(sample.rate, Counter([HIT_PITCH]), {HIT_PITCH: 1.0}, HIT_PITCH)
    return Instrument(sample, tuning, raised, _fades(_level(wave), sample), pitch=HIT_PITCH)


def _tuned(rate: float, asked: Counter[int], ratios: dict[int, float], highest: int) -> tuple[int, int]:
    """Find the tuning that suits the most-played notes best.

    `ratios` is how much faster than recorded each note plays the sample. If the rounding is
    too coarse, the notes are written an octave or more higher.
    """
    often = max(asked, key=lambda p: asked[p])
    results = []
    for raised in range(0, max(HIGHEST - highest, 0) + 1, 12):
        near = rate * ratios[often] / RATE * 4096 * 256 / register(often + raised, 256)
        able = np.arange(int(near * 0.98), int(near * 1.02) + 2)
        cents = np.array([1200 * np.log2(register(p + raised, able) * RATE / 4096 / (rate * ratios[p])) for p in asked])
        best = np.average(cents ** 2, axis=0, weights=list(asked.values())).argmin()
        results.append((float(abs(cents[:, best]).max()), raised, int(able[best])))
        if results[-1][0] <= TUNED:
            break
    _, raised, tuning = min(results)
    return tuning, raised
