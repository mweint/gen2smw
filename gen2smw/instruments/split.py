"""Give the notes of one FM patch as few instruments as it takes for all of them to sound like the game's.

The SNES speeds up a whole recording for a higher note, and can't tell a note that is let go early from one that is
held until it's silent. If one instrument is too far off for that, the notes are split by length or pitch.
"""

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
from gen2smw.instruments.sample import LOUDEST, UNLOOPED, WHOLE, Loop, decibels_per_second, quieter
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.vgm import FRAME

CLOSE = 0.65  # how far off a note may be; from 1 on it's TOO_FAR
WELL = 0.4  # how far off is so little that nothing has to be better
OTHER_RELEASES = -1, -2, -3, 1, 2
# For sounds whose tone goes on changing: the average tone, a loop that starts later, or none
OTHER_LOOPS = *(Loop(start, averages=True) for start in (None, 0.3, 0.4, 0.6, 0.8)), UNLOOPED
HARDLY_HEARD = 0.7  # dB that an instrument may be louder or softer than in the game
CLEARLY_OFF, CLEARLY_BETTER, NO_BETTER = 2.0, 1.0, 0.5  # dB of tone_off that make a longer sample worth it, or not
MOST_PITCHES = 6  # that show how far off the tone of an instrument is
FAR_COST = 10  # instruments that are worth it if none of the notes is CLOSE otherwise


class Group(NamedTuple):
    """Notes that share an instrument."""

    notes: list[Note]
    instrument: Instrument | None  # None if there is no way to make one
    off: float
    make: Callable[..., Instrument | None]  # the instrument with frequencies up to so many Hz
    tone_off: float = 0.0  # as in listen.py, if there is a smaller one
    smaller: Group | None = None  # the same with a shorter sample, whose tone is further off


_Key = Callable[[Note], float]  # what to split notes by
_Maker = Callable[..., Instrument | None]


def split(notes: list[Note], tuning: float, gain: float, top: float, with_commands: bool = False) -> list[Group]:
    """Notes with the same patch and volume, by instrument. The arguments are those of `fm_instrument`.

    `with_commands` is whether the notes have commands of their own for their volume. Then the instruments have none.
    """
    splitter = _Splitter(tuning, gain, top, with_commands)
    groups = splitter.split(notes, (_frames, _pitch))
    return [splitter.with_its_tone(part) for group in groups for part in splitter.by_tone(group)]


def _frames(note: Note) -> float:
    return round((note.end - note.start) / FRAME)


def _pitch(note: Note) -> float:
    return note.hz


def _cost(groups: list[Group]) -> float:
    far = sum(len(group.notes) for group in groups if group.off > CLOSE)
    return len(groups) + FAR_COST * far / sum(len(group.notes) for group in groups)


def _as_loud(maker: Callable[..., Instrument | None], notes: list[Note], tuning: float, gain: float, top: float,
             **settings: Loop) -> Instrument | None:
    """What a maker makes of the notes, on average as loud as they are in the game, if the SNES can play that."""
    instrument = _with_best_release(maker(notes, tuning, gain, top, **settings), notes, tuning, gain)
    off = too_loud(instrument, notes, tuning, gain) if instrument else 0.0
    if abs(off) <= HARDLY_HEARD:
        return instrument
    louder = math.copysign(abs(off) - HARDLY_HEARD, off)
    balanced = replace(instrument, sample=quieter(instrument.sample, louder))
    return balanced if balanced.loudest <= LOUDEST else instrument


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


class _Splitter:
    """Remembers what instruments of the same song have in common."""

    def __init__(self, tuning: float, gain: float, top: float, with_commands: bool) -> None:
        self.tuning = tuning
        self.gain = gain
        self.top = top
        # What makes an instrument, in the order to try them
        self.looping: tuple[_Maker, ...] = (looped_fm_instrument, fading_fm_instrument,
                                            corrected_fm_instrument if with_commands else sliding_fm_instrument)
        self.unlooped: tuple[_Maker, ...] = (partial(fm_instrument, loop=WHOLE),) if with_commands else ()

    def split(self, notes: list[Note], keys: tuple[_Key, ...]) -> list[Group]:
        """As few groups as it takes for the notes to be CLOSE, split by any of the keys."""
        together = self._group(notes)
        if together.off <= CLOSE or not keys:
            return [together]
        ways = [[together], *(self._split_by(key, notes, tuple(other for other in keys if other != key))
                              for key in keys if len({key(note) for note in notes}) > 1)]
        return min(ways, key=_cost)

    def by_tone(self, group: Group) -> list[Group]:
        """The same notes with several samples, if the chip gives low and high ones another tone."""
        pitches = {note.hz for note in group.notes}
        now = self._average_tone_off(group)
        if len(pitches) == 1 or now < CLEARLY_OFF:
            return [group]
        middle = math.sqrt(min(pitches) * max(pitches))
        halves = [self._group([note for note in group.notes if (note.hz > middle) == is_high])
                  for is_high in (False, True)]
        split_up = sum(self._average_tone_off(half) * len(half.notes) for half in halves) / len(group.notes)
        if split_up > now - CLEARLY_BETTER or any(half.off > max(group.off, CLOSE) for half in halves):
            return [group]
        return [part for half in halves for part in self.by_tone(half)]

    def _average_tone_off(self, group: Group) -> float:
        """How far off the tone of its notes is on average, going by the pitches that come most often."""
        if not group.instrument:
            return 0.0
        notes_by_pitch: dict[float, list[Note]] = {}
        for note in group.notes:
            notes_by_pitch.setdefault(note.hz, []).append(note)
        usual = sorted(notes_by_pitch.values(), key=len)[-MOST_PITCHES:]
        off = [tone_off(group.instrument, notes, self.tuning, self.gain) * len(notes) for notes in usual]
        return sum(off) / sum(map(len, usual))

    def with_its_tone(self, group: Group) -> Group:
        """The same notes with a longer sample, if their loop starts long before the tone has settled."""
        if not group.instrument or group.instrument.sample.loop is None:
            return group
        now = tone_off(group.instrument, group.notes, self.tuning, self.gain)
        if now < CLEARLY_OFF:
            return group
        options = []
        for loop in OTHER_LOOPS:
            maker = group.make if loop != UNLOOPED else partial(_as_loud, fm_instrument, group.notes, self.tuning, self.gain)
            make = partial(maker, loop=loop)
            instrument = make(self.top)
            off = furthest_off(instrument, group.notes, self.tuning, self.gain) if instrument else math.inf
            if off <= max(group.off, CLOSE):
                tone = tone_off(instrument, group.notes, self.tuning, self.gain)
                options.append(Group(group.notes, instrument, off, make, tone, group._replace(tone_off=now)))
        least = min((option.tone_off for option in options), default=now)
        if least > now - CLEARLY_BETTER:
            return group
        good = [option for option in options if option.tone_off <= least + NO_BETTER]
        return min(good, key=lambda option: len(option.instrument.sample.data))

    def _split_by(self, key: _Key, notes: list[Note], other_keys: tuple[_Key, ...]) -> list[Group]:
        """Put as many notes as possible in each group, from the lowest key up."""
        values = sorted({key(note) for note in notes})
        groups = []
        while values:
            fits, too_many = 0, len(values) + 1
            best = None
            while too_many - fits > 1:
                count = (fits + too_many) // 2
                group = self._group([note for note in notes if key(note) in values[:count]])
                if group.off <= CLOSE:
                    fits, best = count, group
                else:
                    too_many = count
            if best:
                groups.append(best)
            else:
                fits = 1
                groups += self.split([note for note in notes if key(note) == values[0]], other_keys)
            values = values[fits:]
        return groups

    def _group(self, notes: list[Note]) -> Group:
        """Some notes with the instrument that is closest to them. The usual one is better if it's CLOSE."""
        best = self._closest(notes, (fm_instrument, *self.looping, *self.unlooped))
        if best.instrument and lacks_tremolo(best.instrument, notes, self.tuning):
            tremolo = tremolo_of(notes)
            trembling = self._closest(notes, tuple(partial(maker, tremolo=tremolo) for maker in self.looping))
            if trembling.off <= max(best.off, CLOSE):
                return trembling
        return best

    def _closest(self, notes: list[Note], makers: tuple[Callable[..., Instrument | None], ...]) -> Group:
        """The first instrument that is CLOSE, or else the closest one."""
        best = Group(notes, None, math.inf, makers[0])
        for maker in makers:
            make = partial(_as_loud, maker, notes, self.tuning, self.gain)
            instrument = make(self.top)
            off = furthest_off(instrument, notes, self.tuning, self.gain) if instrument else math.inf
            if off < best.off:
                best = Group(notes, instrument, off, make)
            if best.off <= CLOSE:
                break
        return best
