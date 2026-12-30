"""Make SNES instruments for the square-wave chip.

They share a few samples: one turn of a wave, or a piece of noise. The envelopes make the difference between them.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from gen2smw.emulator import SNES_RATE, render_square
from gen2smw.instruments.envelope import Envelope, Part, average_powers, fit, shape_after, split
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.record import highest_top, pitch_ranges, semitone, tune_to_notes
from gen2smw.instruments.sample import one_turn, piece, shared
from gen2smw.instruments.tuning import far_slides, range_starts
from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.sn76489 import STEP, Shape, SquarePatch, Waveform, is_melodic
from gen2smw.reading.song import Sound, Voices
from gen2smw.reading.vgm import RATE
from gen2smw.reading.vibrato import Vibrato

# Semitones between the notes that one sample is for. The lower a note is below the highest one, the duller it gets.
SPREAD = 24
SHARED_SPREAD = 12  # if they're for several instruments, which can just as well have their own
SETTLED = 0.1  # seconds until a recorded wave repeats itself exactly
LONGEST_NOISE = 0.5  # seconds; a longer note plays the same noise again


@dataclass(frozen=True)
class SquareKind:
    """What notes have in common that are played by the same instrument."""

    waveform: Waveform
    envelope: Envelope
    decibels: float  # how loud they are, below full
    vibrato: Vibrato | None
    pitch_range: int  # which one, by number


def is_square(sound: Sound) -> bool:
    return isinstance(sound, Note) and isinstance(sound.patch, SquarePatch)


def split_notes(voices: Voices) -> Voices:
    """Split the square-wave notes with a volume that one envelope can't follow. Leaves everything else alone."""
    voices = {voice: [part for sound in sounds for part in (_within_reach(sound) if is_square(sound) else [sound])]
              for voice, sounds in voices.items()}
    parts = {}
    for shape, note in _longest([sound for sounds in voices.values() for sound in sounds if is_square(sound)]).items():
        parts[shape] = split(shape, note.end - note.start)
        if not parts[shape]:
            raise ValueError(f"the square-wave chip plays a note at {note.start / RATE:.2f} s "
                             "with a volume that changes in a way the SNES can't follow")
    return {voice: [part for sound in sounds
                    for part in (_split(sound, parts[sound.patch.shape]) if is_square(sound) else [sound])]
            for voice, sounds in voices.items()}


def _within_reach(note: Note) -> Iterator[Note]:
    """The note, or parts of it if it slides further than AddmusicK can."""
    starts = far_slides(note.pitches)
    if not starts:
        yield note
        return
    for start, end in pairwise([note.start, *starts, note.end]):
        rest = shape_after(note.patch.shape, start - note.start)
        yield replace(note.part(start, end, note.attenuation + rest.quieter), strikes_again=start > note.start,
                      patch=replace(note.patch, shape=rest.shape))


def _longest(notes: list[Note]) -> dict[Shape, Note]:
    """The longest note of each shape."""
    longest: dict[Shape, Note] = {}
    for note in notes:
        known = longest.setdefault(note.patch.shape, note)
        if note.end - note.start > known.end - known.start:
            longest[note.patch.shape] = note
    return longest


def _split(note: Note, parts: list[Part]) -> Iterator[Note]:
    """The parts of a note, as notes."""
    for part, after in pairwise([*parts, None]):
        start = note.start + part.start
        end = min(note.start + after.start, note.end) if after else note.end
        if start < end:
            yield replace(note.part(start, end, note.attenuation + part.quieter),
                          patch=replace(note.patch, shape=part.shape))


def square_kinds(notes: list[Note], tuning: float) -> dict[Note, SquareKind]:
    """What kind of note each one is. Each speed of noise is an instrument of its own, like a drum."""
    fits = {shape: fit(shape, note.end - note.start) for shape, note in _longest(notes).items()}
    by_sound: dict[tuple[Waveform, Envelope], list[Note]] = {}
    for note in notes:
        by_sound.setdefault((note.patch.waveform, fits[note.patch.shape].envelope), []).append(note)
    kinds = {}
    for (waveform, envelope), same in by_sound.items():
        pitches = {semitone(note, tuning) for note in same}
        is_melody = any(is_melodic(waveform, note.hz) for note in same)
        starts = range_starts(pitches, SPREAD) if is_melody else sorted(pitches)
        ranges = pitch_ranges(same, starts, tuning)
        for note in same:
            decibels = fits[note.patch.shape].louder - STEP * note.attenuation
            kinds[note] = SquareKind(waveform, envelope, decibels, note.own_vibrato, ranges[note])
    return kinds


def square_instruments(notes_by_kind: dict[SquareKind, list[Note]], tuning: float, gain: float,
                       top: float) -> dict[SquareKind, Instrument]:
    """Make an instrument for each kind of note.

    `tuning` is the song's, `gain` turns the original up or down, and `top` is the highest frequency of noise to keep.
    """
    instruments = {}
    for kinds in _sharing_a_sample(notes_by_kind):
        notes = [note for kind in kinds for note in notes_by_kind[kind]]
        middle = sorted(note.hz for note in notes)[len(notes) // 2]
        if kinds[0].waveform == Waveform.NOISE:
            wave, rate, loop = _noise(middle, max(_sounding(note, kind.envelope) * note.hz / middle
                                                  for kind in kinds for note in notes_by_kind[kind]),
                                      min(top, highest_top(notes, middle)))
        else:
            wave, rate, loop = _turn(kinds[0].waveform, middle, max(hz for note in notes for _, hz in note.pitches))
        powers = [average_powers(notes_by_kind[kind], kind.envelope) for kind in kinds]
        gains = [gain * math.sqrt(in_game / with_envelope) for in_game, with_envelope in powers]
        for kind, sample, (_, with_envelope) in zip(kinds, shared(wave, rate, loop, gains), powers):
            sample = replace(sample, power=sample.power * with_envelope, **vars(kind.envelope))
            instruments[kind] = Instrument(sample, *tune_to_notes(notes_by_kind[kind], tuning, middle, rate),
                                           vibrato=kind.vibrato, audible_seconds=kind.envelope.gone)
    return instruments


def _sharing_a_sample(notes_by_kind: dict[SquareKind, list[Note]]) -> list[list[SquareKind]]:
    """Put kinds together that play the same waveform, and pitches that aren't far apart."""
    groups: list[list[SquareKind]] = []
    pitches = {kind: [midi(hz) for note in notes for _, hz in note.pitches] for kind, notes in notes_by_kind.items()}
    for kind in sorted(notes_by_kind, key=lambda kind: (kind.waveform.value, min(pitches[kind]))):
        first = groups[-1][0] if groups else None
        if first and first.waveform == kind.waveform and max(pitches[kind]) - min(pitches[first]) <= SHARED_SPREAD:
            groups[-1].append(kind)
        else:
            groups.append([kind])
    return groups


def _turn(waveform: Waveform, hz: float, highest: float) -> tuple[np.ndarray, float, int | None]:
    """One turn of a wave with a pitch, for notes up to the `highest`."""
    wave = render_square(waveform, hz, SETTLED + 2 / hz)[round(SETTLED * SNES_RATE):]
    return *one_turn(wave, hz, highest), 0


def _noise(hz: float, seconds: float, top: float) -> tuple[np.ndarray, float, int | None]:
    """Some seconds of noise, or a loop if that's a lot."""
    loops = seconds > LONGEST_NOISE
    seconds = min(seconds, LONGEST_NOISE)
    return *piece(render_square(Waveform.NOISE, hz, seconds + 0.1), seconds, top, loops), 0 if loops else None


def _sounding(note: Note, envelope: Envelope) -> float:
    """How many seconds of a note you hear."""
    return min((note.end - note.start) / RATE, envelope.gone)
