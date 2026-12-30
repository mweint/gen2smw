"""Decide which instruments the song needs, make them, and say which one plays each sound."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.instruments.record import drum_instrument, fades_out, fm_instrument, semitone
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note, Patch
from gen2smw.reading.song import Song, Sound

SPREAD = 18  # semitones per sample; pitching one further up makes it fade too fast


@dataclass(frozen=True)
class _DrumKind:
    drum: int


@dataclass(frozen=True)
class _FmKind:
    """Notes get their own instrument for each patch, volume, vibrato and pitch range."""

    patch: Patch
    attenuation: int
    vibrato: tuple[float, float] | None
    lowest: int  # where the pitch range starts


def make_instruments(song: Song, gain: float, top: float) -> tuple[list[Instrument], Played]:
    """Make the instruments, in the order the song uses them.

    `gain` turns the original up or down, and `top` is the highest frequency to keep.
    """
    every_sound = sorted((sound for sounds in song.voices.values() for sound in sounds), key=lambda sound: sound.start)
    range_starts = _range_starts([sound for sound in every_sound if isinstance(sound, Note)], song.tuning)
    sounds_by_kind: dict[_DrumKind | _FmKind, list[Sound]] = {}
    for sound in every_sound:
        sounds_by_kind.setdefault(_kind(sound, range_starts, song.tuning), []).append(sound)

    instruments = []
    for kind, sounds in sounds_by_kind.items():
        if isinstance(kind, _DrumKind):
            instruments.append(drum_instrument(song.drum_samples[kind.drum], song.drum_rate, gain, top))
        else:
            instruments.append(fm_instrument(sounds, song.tuning, gain, top))

    number = {kind: i for i, kind in enumerate(sounds_by_kind)}
    played = {voice: [(sound, number[_kind(sound, range_starts, song.tuning)]) for sound in sounds]
              for voice, sounds in song.voices.items()}
    return instruments, played


def _kind(sound: Sound, range_starts: dict[Patch, list[int]], tuning: float) -> _DrumKind | _FmKind:
    if isinstance(sound, Hit):
        return _DrumKind(sound.drum)
    lowest = max(start for start in range_starts[sound.patch] if start <= semitone(sound, tuning))
    return _FmKind(sound.patch, sound.attenuation, sound.vibrato, lowest)


def _range_starts(notes: list[Note], tuning: float) -> dict[Patch, list[int]]:
    """Where each patch's pitch ranges start. Only patches that fade out need more than one."""
    notes_by_patch: dict[Patch, list[Note]] = {}
    for note in notes:
        notes_by_patch.setdefault(note.patch, []).append(note)
    range_starts = {}
    for patch, patch_notes in notes_by_patch.items():
        pitches = [semitone(note, tuning) for note in patch_notes]
        lowest, count = min(pitches), max(pitches) - min(pitches) + 1
        ranges = math.ceil(count / SPREAD) if count > SPREAD + 1 and fades_out(patch_notes) else 1
        range_starts[patch] = [lowest + count * i // ranges for i in range(ranges)]
    return range_starts
