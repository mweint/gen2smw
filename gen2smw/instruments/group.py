"""Make the best instrument for some notes of one FM patch, and find out how well it suits them."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import NamedTuple

from gen2smw.instruments.envelope import RATE_STEPS
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.listen import furthest_off, lacks_tremolo, tone_off, too_loud
from gen2smw.instruments.record import (
    corrected_fm_instrument,
    fading_fm_instrument,
    fm_instrument,
    looped_fm_instrument,
    sliding_fm_instrument,
    tremolo_of,
)
from gen2smw.instruments.sample import LOUDEST, WHOLE, Loop, decibels_per_second, quieter
from gen2smw.reading.fm_notes import Note

CLOSE = 0.65  # how far off a note may be; from 1 on it's TOO_FAR
WELL = 0.4  # how far off is so little that nothing has to be better
OTHER_RELEASES = -1, -2, -3, 1, 2
HARDLY_HEARD = 0.7  # dB that an instrument may be louder or softer than in the game
CLEARLY_OFF, CLEARLY_BETTER = 2.0, 1.0  # dB of tone_off that make another sample worth it
MOST_PITCHES = 10  # that show how far off the tone of an instrument is


class Group(NamedTuple):
    """Notes that share an instrument."""

    notes: list[Note]
    instrument: Instrument | None  # None if there is no way to make one
    off: float
    make: Callable[..., Instrument | None]  # the instrument with frequencies up to so many Hz
    tone_off: float = 0.0  # as in listen.py, if there is a smaller one
    smaller: Group | None = None  # the same with a shorter sample, whose tone is further off


_Maker = Callable[..., Instrument | None]


class Grouper:
    """Makes the instruments of one song.

    The arguments are those of `fm_instrument`. `with_commands` is whether the notes have commands of their own for
    their volume. Then the instruments have none.
    """

    def __init__(self, tuning: float, gain: float, top: float, with_commands: bool) -> None:
        self.tuning = tuning
        self.gain = gain
        self.top = top
        # What makes an instrument, in the order to try them
        self.looping: tuple[_Maker, ...] = (looped_fm_instrument, fading_fm_instrument,
                                            corrected_fm_instrument if with_commands else sliding_fm_instrument)
        self.unlooped: tuple[_Maker, ...] = (partial(fm_instrument, loop=WHOLE),) if with_commands else ()

    def group(self, notes: list[Note]) -> Group:
        """Some notes with the instrument that is closest to them. The usual one is better if it's CLOSE."""
        best = self._closest(notes, (fm_instrument, *self.looping, *self.unlooped))
        if best.instrument and lacks_tremolo(best.instrument, notes, self.tuning):
            tremolo = tremolo_of(notes)
            trembling = self._closest(notes, tuple(partial(maker, tremolo=tremolo) for maker in self.looping))
            if trembling.off <= max(best.off, CLOSE):
                return trembling
        return best

    def with_a_loop(self, notes: list[Note]) -> Group:
        """The same if its sample has to loop, which makes it short."""
        return self._closest(notes, self.looping)

    def average_tone_off(self, group: Group) -> float:
        """How far off the tone of its notes is on average, going by the pitches that come most often."""
        if not group.instrument:
            return 0.0
        notes_by_pitch: dict[float, list[Note]] = {}
        for note in group.notes:
            notes_by_pitch.setdefault(note.hz, []).append(note)
        usual = sorted(notes_by_pitch.values(), key=len)[-MOST_PITCHES:]
        off = [tone_off(group.instrument, notes, self.tuning, self.gain) * len(notes) for notes in usual]
        return sum(off) / sum(map(len, usual))

    def _closest(self, notes: list[Note], makers: tuple[Callable[..., Instrument | None], ...]) -> Group:
        """The first instrument that is CLOSE, or else the closest one."""
        best = Group(notes, None, math.inf, makers[0])
        for maker in makers:
            make = partial(as_loud, maker, notes, self.tuning, self.gain)
            instrument = make(self.top)
            off = furthest_off(instrument, notes, self.tuning, self.gain) if instrument else math.inf
            if off < best.off:
                best = Group(notes, instrument, off, make)
            if best.off <= CLOSE:
                break
        return best


def as_loud(maker: Callable[..., Instrument | None], notes: list[Note], tuning: float, gain: float, top: float,
            **settings: Loop) -> Instrument | None:
    """What a maker makes of the notes, on average as loud as they are in the game, if the SNES can play that."""
    instrument = _with_best_release(maker(notes, tuning, gain, top, **settings), notes, tuning, gain)
    return balanced(_without_idle_release(instrument), notes, tuning, gain) if instrument else None


def balanced(instrument: Instrument, notes: list[Note], tuning: float, gain: float) -> Instrument:
    """The same, on average as loud as these notes are in the game, if the SNES can play that."""
    off = too_loud(instrument, notes, tuning, gain)
    if abs(off) <= HARDLY_HEARD:
        return instrument
    louder = math.copysign(abs(off) - HARDLY_HEARD, off)
    other = replace(instrument, sample=quieter(instrument.sample, louder))
    return other if other.loudest <= LOUDEST else instrument


def _with_best_release(instrument: Instrument | None, notes: list[Note], tuning: float,
                       gain: float) -> Instrument | None:
    """The same with the release that suits all notes. The recorded one can fade faster than lower ones do."""
    if not instrument or not instrument.release or furthest_off(instrument, notes, tuning, gain) <= WELL:
        return instrument
    fade = decibels_per_second(instrument.release) * instrument.ring
    releases = [instrument.release, *(instrument.release + faster for faster in OTHER_RELEASES)]
    options = [replace(instrument, release=release, ring=fade / decibels_per_second(release))
               for release in releases if 0 < release < len(RATE_STEPS)]
    return min(options, key=lambda option: furthest_off(option, notes, tuning, gain))


def _without_idle_release(instrument: Instrument) -> Instrument:
    """The same without its release if that fades as fast as a held note. Then its notes are held while they ring."""
    return replace(instrument, release=None) if instrument.release == instrument.sample.envelope.sustain_rate else instrument
