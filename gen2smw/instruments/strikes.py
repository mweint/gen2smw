"""Split FM notes that sound like several ones in a row, because the chip repeats their envelope."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.listen import alone, game_levels, held_apart
from gen2smw.instruments.volume import GONE, STEP
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.song import Voices
from gen2smw.reading.vgm import RATE
from gen2smw.reading.ym2612 import ATTENUATION_STEP, Patch

RISE = 9  # how many dB louder it gets when it strikes again
QUICKLY = 5  # STEPs that takes
NEARLY = 6  # dB below its peak: a strike has started
FAINTEST = 17  # dB below the loudest one
SAME = 0.35  # how far apart the volumes of two strikes may be, as in `held_apart`; an instrument is a bit off as well
VOLUME_STEP = 3  # dB; strikes that are closer together get the same volume


class _Strike(NamedTuple):
    start: float  # seconds from the start of the note
    end: float
    quieter: int  # than the first one, in steps of a note's attenuation


def split_strikes(voices: Voices) -> Voices:
    """The same voices with a note for each time that you hear one start."""
    known: dict[Patch, list[int]] = {}
    return {voice: [strike for sound in sounds
                    for strike in (_split(sound, known.setdefault(sound.patch, [])) if _repeats(sound) else [sound])]
            for voice, sounds in voices.items()}


def _repeats(sound: object) -> bool:
    return isinstance(sound, Note) and hasattr(sound.patch, "operators") and sound.patch.repeats


def _split(note: Note, known: list[int]) -> Iterator[Note]:
    """A note for each strike. `known` are the times since the note began for the ones that sound different so far."""
    strikes = _strikes(note)
    if len(strikes) == 1:
        yield note
        return
    for strike in strikes:
        start, end = (note.start + round(seconds * RATE) for seconds in (strike.start, strike.end))
        end = min(end, note.end)
        part = note.part(start, end, note.attenuation + strike.quieter)
        yield _going_on(note.held_on(start, end), part, known) if strike.start > 0 else part


def _going_on(held: Note, struck: Note, known: list[int]) -> Note:
    """A later strike as a new note or one of the `known` ones, if that sounds the same: then they share a recording.

    Some envelopes don't repeat but stay loud from then on, or their operators drift apart.
    """
    options = [struck] if held.changes else [struck, *(replace(held, since=since) for since in known)]
    note = next((option for option in options if held_apart(held, option) <= SAME), held)
    if note is held and not held.changes:
        known.append(held.since)
    return replace(note, strikes_again=True)


def _strikes(note: Note) -> list[_Strike]:
    lone = alone(note)
    level = game_levels(lone)[:round(lone.end / RATE / STEP)]
    rises = np.flatnonzero(level[QUICKLY:] - level[:-QUICKLY] > RISE)
    rises = rises[level[rises + QUICKLY] > level.max() - FAINTEST]
    first_rises = rises[np.diff(rises, prepend=-2 * QUICKLY) > QUICKLY]
    bounds = [0, *(int(rise) for rise in first_rises if rise > QUICKLY), len(level)]
    strikes: list[_Strike] = []
    for bound, next_bound in pairwise(bounds):
        heard = level[bound:next_bound]
        start = bound + int((heard > heard.max() - NEARLY).argmax()) if bound else 0
        peak = int(heard.argmax())
        end = peak + int(np.append(heard[peak:] < heard[peak] - GONE, True).argmax())
        quieter = round((level[bounds[0]:bounds[1]].max() - heard.max()) / VOLUME_STEP) * VOLUME_STEP
        strikes.append(_Strike(start * STEP, (bound + end) * STEP, round(quieter / ATTENUATION_STEP)))
    return strikes
