"""Make samples smaller where you miss the least, if they don't fit in the SNES's sound memory.

A sample can lose its highest frequencies, loop earlier or loop at all, and notes can use one that was recorded for
others with the same FM patch.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import cache
from typing import TypeVar

from gen2smw.instruments.group import CLOSE, Group, Grouper
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.listen import furthest_off, lacks_tremolo, share_off, tone_off
from gen2smw.instruments.record import borrowed
from gen2smw.instruments.sample import TooLoudError, power_above
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.song import Sound
from gen2smw.reading.vgm import RATE
from gen2smw.reading.ym2612 import Patch

TOPS = range(9600, 3000, -600)  # Hz; the highest frequencies to keep, from the best down
LONGEST_HEARD = 1.0  # seconds; what a note does later matters less
HEARING = 0.3  # twice the power is 2 ** HEARING times as loud

_Made = TypeVar("_Made")


@dataclass(frozen=True, eq=False)
class Recording:
    """An instrument, and the sounds that it was made for."""

    sounds: list[Sound]
    instrument: Instrument
    make: Callable[[float], Instrument | None]  # the same instrument with frequencies up to so many Hz
    patch: Patch | None = None  # of the notes, if they can use the sample of others that have the same
    attenuation: int = 0  # of an FM note that is as loud as the instrument
    top: int = TOPS[0]
    borrowers: tuple[Recording, ...] = ()  # these use its sample instead of their own
    smaller: Recording | None = None  # the same with a shorter sample
    closer: float = 0.0  # how much further off its tone is, as in `share_off`


@dataclass(frozen=True)
class _Way:
    """A way to save memory."""

    saved: int  # bytes
    missed: float  # how much worse the song sounds
    old: tuple[Recording, ...]
    new: Recording


def fit(recordings: list[Recording], room: float, tuning: float, gain: float) -> list[Recording]:
    """The recordings with samples that take up at most `room` bytes. The other arguments are as in `fm_instrument`."""
    while sum(map(len, {recording.instrument.sample.data for recording in recordings})) > room:
        pairs = itertools.permutations(recordings, 2)
        found = [*(way(recording, tuning) for way in (_duller, _shorter) for recording in recordings),
                 *(_looped(recording, tuning, gain) for recording in recordings),
                 *(_shared(owner, borrower, tuning, gain) for owner, borrower in pairs)]
        ways = [way for way in found if way]
        if not ways:
            raise ValueError("the song and its samples don't fit in the SNES's sound memory")
        best = min(ways, key=lambda way: (way.missed / way.saved, -way.saved))
        others = [recording for recording in recordings if recording not in best.old]
        same = next((other for other in others if _is_same(other, best.new)), None)
        recordings = [other for other in others if other is not same] + [_both(same, best.new) if same else best.new]
    return recordings


def _is_same(recording: Recording, other: Recording) -> bool:
    """Whether two recordings have become one: one was split from the other, and has its instrument again."""
    return recording.make is other.make and recording.instrument == other.instrument


def _both(recording: Recording, other: Recording) -> Recording:
    return replace(recording, sounds=[*recording.sounds, *other.sounds],
                   borrowers=(*recording.borrowers, *other.borrowers))


def played_by(recording: Recording, tuning: float) -> Iterator[tuple[list[Sound], Instrument]]:
    """The sounds that use its sample, with the instrument for each lot of them."""
    yield recording.sounds, recording.instrument
    for borrower in recording.borrowers:
        yield borrower.sounds, borrowed(recording.instrument, borrower.sounds, tuning)


def _suits_borrowers(recording: Recording, tuning: float) -> bool:
    """Whether the sounds that use its sample can still do that."""
    return all(instrument for _, instrument in played_by(recording, tuning))


@cache
def _duller(recording: Recording, tuning: float) -> _Way | None:
    """Leave out the highest frequencies that it still has."""
    sample = recording.instrument.sample
    for top in TOPS[TOPS.index(recording.top) + 1:]:
        instrument = _if_not_too_loud(recording.make, top)
        duller = replace(recording, instrument=instrument, top=top)
        if instrument and len(instrument.sample.data) < len(sample.data) and _suits_borrowers(duller, tuning):
            missed = _heard(recording) * power_above(sample, top)
            return _Way(len(sample.data) - len(instrument.sample.data), missed, (recording,), duller)
    return None


def _if_not_too_loud(make: Callable[..., _Made], *settings: object) -> _Made | None:
    """What `make` returns, or None if the SNES can't play it loud enough. A sound can peak higher without its highs."""
    try:
        return make(*settings)
    except TooLoudError:
        return None


@cache
def _shorter(recording: Recording, tuning: float) -> _Way | None:
    """Start its loop before the tone has settled."""
    if not recording.smaller:
        return None
    shorter = replace(recording.smaller, sounds=recording.sounds, borrowers=recording.borrowers)
    saved = len(recording.instrument.sample.data) - len(shorter.instrument.sample.data)
    if saved <= 0 or not _suits_borrowers(shorter, tuning):
        return None
    return _Way(saved, _heard(recording) * recording.closer, (recording,), shorter)


@cache
def _looped(recording: Recording, tuning: float, gain: float) -> _Way | None:
    """Repeat a piece of a sound that was recorded until it's silent, and let the envelope fade."""
    if recording.instrument.sample.loop is not None or recording.smaller or not isinstance(recording.sounds[0], Note):
        return None
    notes = _as_loud(recording.sounds, recording.attenuation)
    group = _if_not_too_loud(_with_a_loop, tuple(notes), tuning, gain)
    instrument = _if_not_too_loud(group.make, recording.top) if group and group.off <= CLOSE else None
    if not instrument or lacks_tremolo(instrument, notes, tuning):
        return None
    looped = replace(recording, instrument=instrument, make=group.make)
    saved = len(recording.instrument.sample.data) - len(instrument.sample.data)
    if saved <= 0 or not all(_lent(looped, borrower, tuning, gain) for borrower in recording.borrowers):
        return None
    closer = share_off(tone_off(instrument, notes, tuning, gain)) - share_off(
        tone_off(recording.instrument, notes, tuning, gain))
    return _Way(saved, _heard(recording) * max(closer, 0), (recording,), looped)


@cache
def _with_a_loop(notes: tuple[Note, ...], tuning: float, gain: float) -> Group:
    has_commands = any(note.volumes or note.sides for note in notes)
    return Grouper(tuning, gain, TOPS[0], has_commands).with_a_loop(list(notes))


@cache
def _shared(owner: Recording, borrower: Recording, tuning: float, gain: float) -> _Way | None:
    """Let one recording's notes use the other one's sample."""
    if not owner.patch or owner.patch != borrower.patch or borrower.borrowers:
        return None
    instrument = _lent(owner, borrower, tuning, gain)
    if not instrument:
        return None
    notes = _as_loud(borrower.sounds, owner.attenuation)
    missed = _loudness(borrower) * share_off(tone_off(instrument, notes, tuning, gain))
    return _Way(len(borrower.instrument.sample.data), missed, (owner, borrower),
                _with_borrower(owner, borrower, tuning, gain))


def _with_borrower(owner: Recording, borrower: Recording, tuning: float, gain: float) -> Recording:
    """A recording whose sample another one's sounds use too.

    If they were split from others there, they go back to those, and don't need a tuning of their own.
    """
    if owner.make in _makers(borrower):
        return _both(owner, borrower)
    for other in owner.borrowers:
        both = _both(other, borrower)
        were_one = other.make in _makers(borrower) or borrower.make in _makers(other)
        if were_one and _lent(owner, both, tuning, gain):
            return replace(owner, borrowers=(*(one for one in owner.borrowers if one is not other), both))
    return replace(owner, borrowers=(*owner.borrowers, borrower))


def _makers(recording: Recording | None) -> list[Callable[[float], Instrument | None]]:
    """What makes its instrument, and each shorter one."""
    return [recording.make, *_makers(recording.smaller)] if recording else []


def _lent(owner: Recording, borrower: Recording, tuning: float, gain: float) -> Instrument | None:
    """One recording's instrument for the notes of another one, if they're CLOSE with it."""
    if owner.instrument.slides and any(note.volumes or note.sides for note in borrower.sounds):
        return None  # AddmusicK can't slide a volume that the note has commands for
    instrument = borrowed(owner.instrument, borrower.sounds, tuning)
    notes = _as_loud(borrower.sounds, owner.attenuation)
    return instrument if instrument and furthest_off(instrument, notes, tuning, gain) <= CLOSE else None


def _as_loud(notes: list[Note], attenuation: int) -> list[Note]:
    """The notes as loud as the instrument was recorded."""
    return [replace(note, attenuation=attenuation) for note in notes]


def _heard(recording: Recording) -> float:
    """How much you hear of its sample."""
    return sum(map(_loudness, (recording, *recording.borrowers)))


def _loudness(recording: Recording) -> float:
    """How much you hear of it in the song."""
    seconds = sum(min((sound.end - sound.start) / RATE, LONGEST_HEARD) for sound in recording.sounds)
    return seconds * recording.instrument.sample.power ** HEARING
