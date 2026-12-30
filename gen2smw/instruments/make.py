"""Decide which instruments the song needs, make them, and say which one plays each sound."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterator
from dataclasses import dataclass, replace
from functools import cache, partial
from itertools import chain

from gen2smw.instruments.carried import carry_over, without_silent_notes
from gen2smw.instruments.changing import split_changes, with_all_changes
from gen2smw.instruments.group import Group, balanced
from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.instruments.listen import share_off
from gen2smw.instruments.record import buzzes, drum_instrument, fades_out, pitch_ranges, semitone
from gen2smw.instruments.room import TOPS, Recording, fit, played_by
from gen2smw.instruments.sample import quieter
from gen2smw.instruments.split import split
from gen2smw.instruments.square import SquareKind, is_square, split_notes, square_instruments, square_kinds
from gen2smw.instruments.strikes import split_strikes
from gen2smw.instruments.tuning import WIDEST, range_starts
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Before, Note, Patch
from gen2smw.reading.held_sound import Change
from gen2smw.reading.song import Song, Sound, Voices, identity, moved, same_times
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import ATTENUATION_STEP

SPREAD = 18  # semitones per sample; pitching one further up makes it fade too fast
CHANGING_SPREAD = 5  # the same if the tone changes during the notes, which is faster further up too
HARDLY_QUIETER = 1  # dB; the whole song can be this much softer if no instrument has to be amplified then
AT_LEAST = 0.05  # dB; how much softer it gets then, or the rounding could still be over the highest volume
UNSUPPORTED = 3  # how far off an instrument may be if there is no better way, as in `furthest_off`


@dataclass(frozen=True)
class _DrumKind:
    drum: int


@dataclass(frozen=True)
class _FmKind:
    """Notes get their own sample for each patch, vibrato, pitch range, and what is before them if you hear that."""

    patch: Patch
    vibrato: Vibrato | None
    pitch_range: int  # which one, by number
    attenuation: int | None  # only if it changes the tone
    before: Before | None
    changes: tuple[Change, ...]  # of the instrument, in the longest note
    since: int  # as in Note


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
                instruments |= self._for_sounds(instrument, sounds, recording.attenuation)
        instruments = _not_amplified(instruments)
        every_sound = sorted((sound for sounds in self.voices.values() for sound in sounds),
                             key=lambda sound: sound.start)
        different = [*dict.fromkeys(instruments[sound] for sound in every_sound)]
        number = {instrument: i for i, instrument in enumerate(different)}
        played = {voice: [(sound, number[instruments[sound]]) for sound in sounds]
                  for voice, sounds in self.voices.items()}
        return different, played

    def _for_sounds(self, instrument: Instrument, sounds: list[Sound], attenuation: int) -> dict[Sound, Instrument]:
        """The instrument for each of its sounds. The softer ones are balanced too, because they can be the high ones."""
        by_attenuation: dict[int, list[Sound]] = {}
        for sound in sounds:
            by_attenuation.setdefault(sound.attenuation if isinstance(sound, Note) else 0, []).append(sound)
        instruments = {}
        for same in by_attenuation.values():
            if len(by_attenuation) > 1:
                as_recorded = [replace(note, attenuation=attenuation) for note in same]
                as_loud = balanced(instrument, as_recorded, self.tuning, self.gain)
            else:
                as_loud = instrument
            instruments |= {sound: _for_sound(as_loud, sound, attenuation) for sound in same}
        return instruments


def _not_amplified(instruments: dict[Sound, Instrument]) -> dict[Sound, Instrument]:
    """The same instruments, but all of them a bit softer if AddmusicK's v is enough for the loudest one then."""
    too_loud = 20 * math.log10(1 + max(instrument.amplification for instrument in instruments.values()) / 256)
    if not 0 < too_loud <= HARDLY_QUIETER:
        return instruments
    softer = {instrument: replace(instrument, sample=quieter(instrument.sample, too_loud + AT_LEAST))
              for instrument in set(instruments.values())}
    return {sound: softer[instrument] for sound, instrument in instruments.items()}


def record_song(song: Song, gain: float) -> RecordedSong:
    """Record all sounds of a song. `gain` turns the original up or down."""
    voices = _in_one_loop(split_sounds(carry_over(song.voices)), song.loop_steps)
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
    for ranges in _families(sounds_by_kind):
        recordings += _fm_recordings(ranges, song.tuning, gain)
    square_notes = {kind: sounds for kind, sounds in sounds_by_kind.items() if isinstance(kind, SquareKind)}
    made = square_instruments(square_notes, song.tuning, gain, TOPS[0])
    squares = {note: made[kind] for kind, notes in square_notes.items() for note in notes}
    return RecordedSong(voices, song.tuning, gain, recordings, squares)


def split_sounds(voices: Voices) -> Voices:
    """The same voices, where a sound that the SNES needs several notes for is as many, and one you don't hear is none."""
    return split_strikes(split_changes(split_notes(without_silent_notes(voices))))


def _in_one_loop(voices: Voices, loop: range | None) -> Voices:
    """The parts of a sound that start after the end of the loop belong to its start.

    If the song has an intro, they can be there already, because it ends with the same sound.
    """
    if not loop:
        return voices
    inside = {voice: [sound for sound in sounds if sound.start < loop.stop] for voice, sounds in voices.items()}
    known: dict[Hashable, list[Sound]] = {}
    for sound in chain(*inside.values()):
        known.setdefault(identity(sound), []).append(sound)
    for voice, sounds in voices.items():
        later = [moved(sound, -len(loop)) for sound in sounds if sound.start >= loop.stop]
        inside[voice] += [sound for sound in later
                          if not any(same_times(sound, other) for other in known.get(identity(sound), []))]
        inside[voice].sort(key=lambda sound: sound.start)
    return inside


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
    all_changes = with_all_changes(fm_notes)
    ranges = _ranges(fm_notes, all_changes, tuning)
    kinds: dict[Sound, _Kind] = {sound: _DrumKind(sound.drum) for sound in sounds if isinstance(sound, Hit)}
    kinds |= square_kinds([sound for sound in sounds if is_square(sound)], tuning)
    with_other_vibrato: dict[_FmKind, _FmKind] = {}
    for note in sorted(fm_notes, key=lambda note: note.has_own_vibrato):  # which can use the instrument of any others
        attenuation = note.attenuation if note.patch.tone_depends_on_volume else None
        kind = _FmKind(note.patch, note.vibrato, ranges[note], attenuation, note.before, all_changes[note], note.since)
        any_vibrato = with_other_vibrato.setdefault(replace(kind, vibrato=None), kind)
        kinds[note] = any_vibrato if note.has_own_vibrato else kind
    return kinds


def _families(sounds_by_kind: dict[_Kind, list[Sound]]) -> list[list[list[Note]]]:
    """The notes of the kinds that could share an instrument: only their pitches or what is before them differs."""
    families: dict[_FmKind, list[list[Note]]] = {}
    for kind, notes in sounds_by_kind.items():
        if isinstance(kind, _FmKind):
            families.setdefault(replace(kind, pitch_range=0, before=None), []).append(notes)
    return [ranges for family in families.values()
            for ranges in ([[notes] for notes in family] if buzzes([*chain(*family)]) else [family])]


def _fm_recordings(ranges: list[list[Note]], tuning: float, gain: float) -> list[Recording]:
    """The instruments for the notes of a family. They're all recorded as loud as the loudest."""
    notes = [*chain(*ranges)]
    least = min(note.attenuation for note in notes)
    originals = {replace(note, attenuation=least): note for note in notes}
    as_loud = [[replace(note, attenuation=least) for note in in_range] for in_range in ranges]
    recordings = []
    for group in _groups(as_loud, tuning, gain):
        sounds = [originals[note] for note in group.notes]
        # A sound that an envelope restarts has the same pitch at every key, so another key's sample is no use
        cant_share = notes[0].patch.tone_depends_on_volume or any(note.changes for note in notes) or buzzes(notes)
        patch = None if cant_share else notes[0].patch
        recordings.append(_recording(group, sounds, patch, least))
    return recordings


def _recording(group: Group, sounds: list[Note], patch: Patch | None, attenuation: int) -> Recording:
    """A group's instrument, with the shorter ones that its sounds could have instead."""
    recording = Recording(sounds, group.instrument, group.make, patch, attenuation)
    if not group.smaller:
        return recording
    smaller = _recording(group.smaller, sounds, patch, attenuation)
    return replace(recording, smaller=smaller, closer=share_off(group.smaller.tone_off) - share_off(group.tone_off))


def _groups(ranges: list[list[Note]], tuning: float, gain: float) -> Iterator[Group]:
    """The notes by instrument. Those that an instrument can't follow by itself have commands for their volume.

    So do those whose volume the game changes. Then their instrument can't slide.
    """
    for group in split(ranges, tuning, gain, TOPS[0]):
        slides = group.instrument is not None and group.instrument.slides
        needs_commands = [note for note in group.notes
                          if group.off > UNSUPPORTED or slides and (note.volumes or note.sides)]
        if len(needs_commands) < len(group.notes):
            yield group._replace(notes=[note for note in group.notes if note not in needs_commands])
        if needs_commands:
            yield from split([needs_commands], tuning, gain, TOPS[0], with_commands=True)


def _ranges(notes: list[Note], all_changes: dict[Note, tuple[Change, ...]], tuning: float) -> dict[Note, int]:
    """The pitch range that each note is in, by number.

    Sounds that change, fade out or play very many notes need more than one.
    """
    notes_by_sound: dict[tuple, list[Note]] = {}
    for note in notes:
        notes_by_sound.setdefault((note.patch, all_changes[note], note.since), []).append(note)
    ranges = {}
    for same in notes_by_sound.values():
        pitches = {semitone(note, tuning) for note in same}
        if any(note.last_change for note in same):
            starts = range_starts(pitches, CHANGING_SPREAD)
        elif len(pitches) > 1 and buzzes(same):
            starts = sorted(pitches)
        else:
            fades_too_fast = max(pitches) - min(pitches) > SPREAD and fades_out(same)
            starts = range_starts(pitches, SPREAD if fades_too_fast else WIDEST)
        ranges |= pitch_ranges(same, starts, tuning)
    return ranges
