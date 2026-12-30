"""Give the notes of one FM patch as few instruments as it takes for all of them to sound like the game's.

The SNES speeds up a whole recording for a higher note, and can't tell a note that is let go early from one that is
held until it's silent. If one instrument is too far off for that, the notes are split by length or pitch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

from gen2smw.instruments.group import CLEARLY_BETTER, CLEARLY_OFF, CLOSE, Group, Grouper, as_loud
from gen2smw.instruments.listen import furthest_off, tone_off
from gen2smw.instruments.record import fm_instrument
from gen2smw.instruments.sample import UNLOOPED, Loop
from gen2smw.instruments.sharing import share
from gen2smw.instruments.slid import by_slide, slid_fm_instrument
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.vgm import FRAME

# For sounds whose tone goes on changing: the average tone, a loop that starts later, or none
OTHER_LOOPS = *(Loop(start, averages=True) for start in (None, 0.3, 0.4, 0.6, 0.8)), UNLOOPED
NO_BETTER = 0.5  # dB of tone_off that don't make a longer sample worth it
FAR_COST = 10  # instruments that are worth it if none of the notes is CLOSE otherwise

_Key = Callable[[Note], float]  # what to split notes by


def split(ranges: list[list[Note]], tuning: float, gain: float, top: float, with_commands: bool = False) -> list[Group]:
    """Notes with the same patch and volume, by instrument. The arguments are those of `Grouper`.

    Notes in different ranges only share an instrument if one that is made for some of them suits the others.
    """
    grouper = Grouper(tuning, gain, top, with_commands)
    groups = [part for notes in ranges for group in _split(notes, (_frames, _pitch), grouper)
              for part in _by_tone(group, grouper)]
    return [part for group in share(groups, grouper) for part in _by_slide(_with_its_tone(group, grouper), grouper)]


def _frames(note: Note) -> float:
    return round((note.end - note.start) / FRAME)


def _pitch(note: Note) -> float:
    return note.hz


def _cost(groups: list[Group]) -> float:
    far = sum(len(group.notes) for group in groups if group.off > CLOSE)
    return len(groups) + FAR_COST * far / sum(len(group.notes) for group in groups)


def _split(notes: list[Note], keys: tuple[_Key, ...], grouper: Grouper) -> list[Group]:
    """As few groups as it takes for the notes to be CLOSE, split by any of the keys."""
    together = grouper.group(notes)
    if together.off <= CLOSE or not keys:
        return [together]
    ways = [[together], *(_split_by(key, notes, tuple(other for other in keys if other != key), grouper)
                          for key in keys if len({key(note) for note in notes}) > 1)]
    return min(ways, key=_cost)


def _split_by(key: _Key, notes: list[Note], other_keys: tuple[_Key, ...], grouper: Grouper) -> list[Group]:
    """Put as many notes as possible in each group, from the lowest key up."""
    values = sorted({key(note) for note in notes})
    groups = []
    while values:
        fits, too_many = 0, len(values) + 1
        best = None
        while too_many - fits > 1:
            count = (fits + too_many) // 2
            group = grouper.group([note for note in notes if key(note) in values[:count]])
            if group.off <= CLOSE:
                fits, best = count, group
            else:
                too_many = count
        if best:
            groups.append(best)
        else:
            fits = 1
            groups += _split([note for note in notes if key(note) == values[0]], other_keys, grouper)
        values = values[fits:]
    return groups


def _by_tone(group: Group, grouper: Grouper) -> list[Group]:
    """The same notes with several samples, if the chip gives low and high ones another tone."""
    pitches = {note.hz for note in group.notes}
    now = grouper.average_tone_off(group)
    if len(pitches) == 1 or now < CLEARLY_OFF:
        return [group]
    middle = math.sqrt(min(pitches) * max(pitches))
    halves = [grouper.group([note for note in group.notes if (note.hz > middle) == is_high])
              for is_high in (False, True)]
    split_up = sum(grouper.average_tone_off(half) * len(half.notes) for half in halves) / len(group.notes)
    if split_up > now - CLEARLY_BETTER or any(half.off > max(group.off, CLOSE) for half in halves):
        return [group]
    return [part for half in halves for part in _by_tone(half, grouper)]


def _with_its_tone(group: Group, grouper: Grouper) -> Group:
    """The same notes with a longer sample, if their loop starts long before the tone has settled."""
    tuning, gain = grouper.tuning, grouper.gain
    if not group.instrument or group.instrument.sample.loop is None:
        return group
    now = tone_off(group.instrument, group.notes, tuning, gain)
    if now < CLEARLY_OFF:
        return group
    options = []
    for loop in OTHER_LOOPS:
        maker = group.make if loop != UNLOOPED else partial(as_loud, fm_instrument, group.notes, tuning, gain)
        make = partial(maker, loop=loop)
        instrument = make(grouper.top)
        off = furthest_off(instrument, group.notes, tuning, gain) if instrument else math.inf
        if off <= max(group.off, CLOSE):
            tone = tone_off(instrument, group.notes, tuning, gain)
            options.append(Group(group.notes, instrument, off, make, tone, group._replace(tone_off=now)))
    least = min((option.tone_off for option in options), default=now)
    if least > now - CLEARLY_BETTER:
        return group
    good = [option for option in options if option.tone_off <= least + NO_BETTER]
    return min(good, key=lambda option: len(option.instrument.sample.data))


def _by_slide(group: Group, grouper: Grouper) -> list[Group]:
    """The same notes, but each slide has its own recording if the tone is clearly closer with that."""
    if not group.instrument:
        return [group]
    groups, others = [], [note for note in group.notes if not note.slides_far]
    for notes in by_slide([note for note in group.notes if note.slides_far]):
        before = _only(notes, group, grouper)
        after = _along_slide(before, grouper) if before.tone_off >= CLEARLY_OFF else before
        if after.off <= max(group.off, CLOSE) and after.tone_off <= before.tone_off - CLEARLY_BETTER:
            groups.append(after)
        else:
            others += notes
    return [*groups, group._replace(notes=[note for note in group.notes if note in others])] if others else groups


def _only(notes: list[Note], group: Group, grouper: Grouper) -> Group:
    """Some of a group's notes with its instrument, and how far off the tone of these is."""
    some = group._replace(notes=notes, smaller=group.smaller and _only(notes, group.smaller, grouper))
    return some._replace(tone_off=grouper.average_tone_off(some))


def _along_slide(group: Group, grouper: Grouper) -> Group:
    """Notes that slide alike with a recording of that, which is longer than the one they have."""
    make = partial(as_loud, slid_fm_instrument, group.notes, grouper.tuning, grouper.gain)
    instrument = make(grouper.top)
    slid = Group(group.notes, instrument, furthest_off(instrument, group.notes, grouper.tuning, grouper.gain), make,
                 smaller=group)
    return slid._replace(tone_off=grouper.average_tone_off(slid))
