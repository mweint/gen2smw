"""Decide which instruments the song needs, make them, and say which one plays each sound."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache, partial

from gen2smw.instruments.carried import carry_over
from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.instruments.listen import share_off
from gen2smw.instruments.record import drum_instrument, fades_out, semitone
from gen2smw.instruments.room import TOPS, Recording, fit, played_by
from gen2smw.instruments.sample import quieter
from gen2smw.instruments.split import split
from gen2smw.instruments.square import SquareKind, is_square, split_notes, square_instruments, square_kinds
from gen2smw.instruments.strikes import split_strikes
from gen2smw.instruments.tuning import HIGHEST, LOWEST, range_starts
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Before, Note, Patch
from gen2smw.reading.song import Song, Sound, Voices
from gen2smw.reading.vgm import RATE
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import ATTENUATION_STEP

SPREAD = 18  # semitones per sample; pitching one further up makes it fade too fast
WIDEST = HIGHEST - LOWEST - 11  # semitones that AddmusicK always has, in one octave or another
UNSUPPORTED = 2  # how far off an instrument may be if there is no better way, as in `furthest_off`


@dataclass(frozen=True)
class _DrumKind:
    drum: int


@dataclass(frozen=True)
class _FmKind:
    """Notes get their own sample for each patch, vibrato, pitch range, and what is before them if you hear that."""

    patch: Patch
    vibrato: Vibrato | None
    lowest: int  # where the pitch range starts
    attenuation: int | None  # only if it changes the tone
    before: Before | None


_Kind = _DrumKind | _FmKind | SquareKind


@dataclass(frozen=True)
class RecordedSong:
    """The song's sounds with an instrument for each, as good as they get."""

    voices: Voices
    tuning: float
    gain: float
    recordings: list[Recording]
    squares: dict[Note, Instrument]  # they're small already

    def instruments(self, room: float = math.inf) -> tuple[list[Instrument], Played]:
        """The instruments, in the order the song uses them. There's one for each volume and side of a sample.

        All samples together take up at most `room` bytes. If that's too few, this raises ValueError.
        """
        square_bytes = sum(map(len, {instrument.sample.data for instrument in self.squares.values()}))
        instruments: dict[Sound, Instrument] = {**self.squares}
        for recording in fit(self.recordings, room - square_bytes, self.tuning, self.gain):
            for sounds, instrument in played_by(recording, self.tuning):
                instruments |= {sound: _for_sound(instrument, sound, recording.attenuation) for sound in sounds}
        every_sound = sorted((sound for sounds in self.voices.values() for sound in sounds),
                             key=lambda sound: sound.start)
        different = [*dict.fromkeys(instruments[sound] for sound in every_sound)]
        number = {instrument: i for i, instrument in enumerate(different)}
        played = {voice: [(sound, number[instruments[sound]]) for sound in sounds]
                  for voice, sounds in self.voices.items()}
        return different, played


def record_song(song: Song, gain: float) -> RecordedSong:
    """Record all sounds of a song. `gain` turns the original up or down."""
    voices = split_sounds(carry_over(song.voices))
    every_sound = sorted((sound for sounds in voices.values() for sound in sounds), key=lambda sound: sound.start)
    kinds = _kinds(every_sound, song.tuning)
    sounds_by_kind: dict[_Kind, list[Sound]] = {}
    for sound in every_sound:
        sounds_by_kind.setdefault(kinds[sound], []).append(sound)

    recordings = []
    for kind, sounds in sounds_by_kind.items():
        if isinstance(kind, _DrumKind):
            make = partial(drum_instrument, song.drums[kind.drum], sounds, gain)
            recordings.append(Recording(sounds, make(TOPS[0]), make))
        elif isinstance(kind, _FmKind):
            recordings += _fm_recordings(sounds, song.tuning, gain)
    square_notes = {kind: sounds for kind, sounds in sounds_by_kind.items() if isinstance(kind, SquareKind)}
    made = square_instruments(square_notes, song.tuning, gain, TOPS[0])
    squares = {note: made[kind] for kind, notes in square_notes.items() for note in notes}
    return RecordedSong(voices, song.tuning, gain, recordings, squares)


def split_sounds(voices: Voices) -> Voices:
    """The same voices, where a sound that the SNES needs several notes for is as many."""
    return split_strikes(split_notes(voices))


@cache
def _quieter(instrument: Instrument, steps: int) -> Instrument:
    return replace(instrument, sample=quieter(instrument.sample, ATTENUATION_STEP * steps))


def _for_sound(instrument: Instrument, sound: Sound, attenuation: int) -> Instrument:
    """The instrument with the volume, side and vibrato of a sound. It's as loud as an FM note with this attenuation."""
    if isinstance(sound, Note):
        instrument = _quieter(instrument, sound.attenuation - attenuation)
        if sound.has_own_vibrato:
            instrument = replace(instrument, vibrato=sound.own_vibrato)
    return replace(instrument, speakers=sound.speakers)


def _kinds(sounds: list[Sound], tuning: float) -> dict[Sound, _Kind]:
    """What kind each sound is."""
    fm_notes = [sound for sound in sounds if isinstance(sound, Note) and not is_square(sound)]
    starts = _range_starts(fm_notes, tuning)
    kinds: dict[Sound, _Kind] = {sound: _DrumKind(sound.drum) for sound in sounds if isinstance(sound, Hit)}
    kinds |= square_kinds([sound for sound in sounds if is_square(sound)], tuning)
    for note in fm_notes:
        lowest = max(start for start in starts[note.patch] if start <= semitone(note, tuning))
        attenuation = note.attenuation if note.patch.tone_depends_on_volume else None
        kinds[note] = _FmKind(note.patch, note.vibrato, lowest, attenuation, note.before)
    return kinds


def _fm_recordings(notes: list[Note], tuning: float, gain: float) -> list[Recording]:
    """The instruments for the notes of a kind. They're all recorded as loud as the loudest."""
    least = min(note.attenuation for note in notes)
    originals = {replace(note, attenuation=least): note for note in notes}
    recordings = []
    for group in split(list(originals), tuning, gain, TOPS[0]):
        same = [originals[note] for note in group.notes]
        if group.off > UNSUPPORTED:
            raise ValueError(f"the sound at {min(note.start for note in same) / RATE:.2f} s gets louder and softer "
                             "in a way that isn't supported")
        patch = None if notes[0].patch.tone_depends_on_volume else notes[0].patch
        recording = Recording(same, group.instrument, group.make, patch, least)
        if group.smaller:
            closer = share_off(group.smaller.tone_off) - share_off(group.tone_off)
            smaller = replace(recording, instrument=group.smaller.instrument, make=group.smaller.make)
            recording = replace(recording, smaller=smaller, closer=closer)
        recordings.append(recording)
    return recordings


def _range_starts(notes: list[Note], tuning: float) -> dict[Patch, list[int]]:
    """Where each patch's pitch ranges start. Those that fade out or play very many notes need more than one."""
    notes_by_patch: dict[Patch, list[Note]] = {}
    for note in notes:
        notes_by_patch.setdefault(note.patch, []).append(note)
    starts = {}
    for patch, patch_notes in notes_by_patch.items():
        pitches = {semitone(note, tuning) for note in patch_notes}
        fades_too_fast = max(pitches) - min(pitches) > SPREAD and fades_out(patch_notes)
        starts[patch] = range_starts(pitches, SPREAD if fades_too_fast else WIDEST)
    return starts
