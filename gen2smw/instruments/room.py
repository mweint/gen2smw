"""Make samples smaller where you miss the least, if they don't fit in the SNES's sound memory.

A sample can lose its highest frequencies or loop earlier, and notes can use one that was recorded for others with the
same FM patch.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import cache

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.listen import furthest_off, share_off, tone_off
from gen2smw.instruments.record import borrowed
from gen2smw.instruments.sample import power_above
from gen2smw.instruments.split import CLOSE
from gen2smw.reading.song import Sound
from gen2smw.reading.vgm import RATE
from gen2smw.reading.ym2612 import Patch

TOPS = range(9600, 3000, -600)  # Hz; the highest frequencies to keep, from the best down
LONGEST_HEARD = 1.0  # seconds; what a note does later matters less
HEARING = 0.3  # twice the power is 2 ** HEARING times as loud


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
    while sum(len(recording.instrument.sample.data) for recording in recordings) > room:
        pairs = itertools.permutations(recordings, 2)
        found = [*(way(recording, tuning) for way in (_duller, _shorter) for recording in recordings),
                 *(_shared(owner, borrower, tuning, gain) for owner, borrower in pairs)]
        ways = [way for way in found if way]
        if not ways:
            raise ValueError("the song and its samples don't fit in the SNES's sound memory")
        best = min(ways, key=lambda way: (way.missed / way.saved, -way.saved))
        recordings = [recording for recording in recordings if recording not in best.old] + [best.new]
    return recordings


def played_by(recording: Recording, tuning: float) -> Iterator[tuple[list[Sound], Instrument]]:
    """The sounds that use its sample, with the instrument for each lot of them."""
    yield recording.sounds, recording.instrument
    for borrower in recording.borrowers:
        yield borrower.sounds, borrowed(recording.instrument, recording.sounds, borrower.sounds, tuning)


def _suits_borrowers(recording: Recording, tuning: float) -> bool:
    """Whether the sounds that use its sample can still do that."""
    return all(instrument for _, instrument in played_by(recording, tuning))


@cache
def _duller(recording: Recording, tuning: float) -> _Way | None:
    """Leave out the highest frequencies that it still has."""
    sample = recording.instrument.sample
    for top in TOPS[TOPS.index(recording.top) + 1:]:
        instrument = recording.make(top)
        duller = replace(recording, instrument=instrument, top=top)
        if instrument and len(instrument.sample.data) < len(sample.data) and _suits_borrowers(duller, tuning):
            missed = _heard(recording) * power_above(sample, top)
            return _Way(len(sample.data) - len(instrument.sample.data), missed, (recording,), duller)
    return None


@cache
def _shorter(recording: Recording, tuning: float) -> _Way | None:
    """Start its loop before the tone has settled."""
    if not recording.smaller:
        return None
    shorter = replace(recording.smaller, borrowers=recording.borrowers)
    saved = len(recording.instrument.sample.data) - len(shorter.instrument.sample.data)
    if saved <= 0 or not _suits_borrowers(shorter, tuning):
        return None
    return _Way(saved, _heard(recording) * recording.closer, (recording,), shorter)


@cache
def _shared(owner: Recording, borrower: Recording, tuning: float, gain: float) -> _Way | None:
    """Let one recording's notes use the other one's sample."""
    if not owner.patch or owner.patch != borrower.patch or borrower.borrowers:
        return None
    as_loud = [replace(note, attenuation=owner.attenuation) for note in borrower.sounds]
    instrument = borrowed(owner.instrument, owner.sounds, borrower.sounds, tuning)
    if not instrument or furthest_off(instrument, as_loud, tuning, gain) > CLOSE:
        return None
    missed = _loudness(borrower) * share_off(tone_off(instrument, as_loud, tuning, gain))
    return _Way(len(borrower.instrument.sample.data), missed, (owner, borrower),
                replace(owner, borrowers=(*owner.borrowers, borrower)))


def _heard(recording: Recording) -> float:
    """How much you hear of its sample."""
    return sum(map(_loudness, (recording, *recording.borrowers)))


def _loudness(recording: Recording) -> float:
    """How much you hear of it in the song."""
    seconds = sum(min((sound.end - sound.start) / RATE, LONGEST_HEARD) for sound in recording.sounds)
    return seconds * recording.instrument.sample.power ** HEARING
