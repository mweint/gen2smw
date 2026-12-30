"""Find notes that don't start like they would alone, because the chip hasn't forgotten the one before.

Its envelopes go on from where they are. If they rise slowly, a note that comes soon after another one has no attack.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from functools import cache
from itertools import pairwise
from statistics import median
from typing import NamedTuple

import numpy as np

from gen2smw.emulator import render_note
from gen2smw.instruments.listen import alone, tone_apart, volume_apart
from gen2smw.reading.fm_notes import Before, Note
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.song import Sound, Voices
from gen2smw.reading.vgm import RATE
from gen2smw.reading.ym2612 import Patch

# dB that the tone of a patch's usual note has to be off after another for this to be worth another sample
CLEARLY_DIFFERENT = 6
DIFFERENT = 5 / 6  # of that; how far each note may be off then
STARTING, CRAWLING = 0.2, 2.56  # seconds of a note to compare, and of one that gets loud very slowly
SHORTEST, STEP, LONGEST = 0.02, 2, 1.28  # seconds are rounded to SHORTEST or a STEP times as long, up to LONGEST
LONGEST_CRAWL = 10.24  # the same for a note that gets loud very slowly
SILENT = 12  # dB softer than a note is by itself; you don't hear it anymore


class _Start(NamedTuple):
    note: Note  # only as long as its start
    before: Before


def carry_over(voices: Voices) -> Voices:
    """The same voices, where a note knows what was before it if you hear that."""
    starts = _starts(voices)
    alike = _alike(starts.values())
    return {voice: [replace(sound, before=alike[starts[sound]]) if sound in starts else sound for sound in sounds]
            for voice, sounds in voices.items()}


def without_silent_notes(voices: Voices) -> Voices:
    """The same voices without the short notes that never get loud, because their envelopes go on from their end."""
    silent = {note for note, start in _starts(voices).items() if _is_silent(note, start)}
    return {voice: [sound for sound in sounds if sound not in silent] for voice, sounds in voices.items()}


def _is_silent(note: Note, start: _Start) -> bool:
    if (note.end - note.start) / RATE > STARTING:
        return False  # it can still get loud
    by_itself, after_another = (float(np.mean(_heard(start.note, before) ** 2)) for before in (None, start.before))
    return after_another < by_itself / 10 ** (SILENT / 10)


def _starts(voices: Voices) -> dict[Note, _Start]:
    """The start of every note that may go on from the one before it."""
    pairs = {note: earlier for sounds in voices.values() for earlier, note in pairwise(sounds)
             if _may_go_on(earlier, note)}
    examples = {(note.patch, note.octave): note for note in pairs}
    return {note: _start(note, _before(note, pairs), examples[note.patch, note.octave]) for note in pairs}


def _may_go_on(earlier: Sound, note: Sound) -> bool:
    if not isinstance(earlier, Note) or not isinstance(note, Note):
        return False
    if isinstance(earlier.patch, SquarePatch) or isinstance(note.patch, SquarePatch):
        return False
    has_one_pitch = not earlier.patch.apart and not note.patch.apart
    return note.patch.has_slow_attack and (earlier.patch == note.patch or has_one_pitch)


def _before(note: Note, pairs: dict[Note, Note]) -> Before:
    """What comes right before a note, by the `pairs` of each note and the one before it.

    If it gets loud very slowly, how loud it already is also depends on what was before that.
    """
    earlier, longest = pairs[note], _limits(note)[1]
    before = Before(rounded((earlier.end - earlier.start) / RATE, longest),
                    rounded((note.start - earlier.end) / RATE, longest),
                    earlier.patch if earlier.patch != note.patch else None)
    if note.patch.crawls and earlier in pairs:
        first = _before(earlier, {earlier: pairs[earlier]})
        return before._replace(earlier=first._replace(patch=first.patch or before.patch))
    return before


def _start(note: Note, before: Before, example: Note) -> _Start:
    """The start of a note, played at the pitch of the `example`."""
    compared, longest = _limits(note)
    seconds = min((note.end - note.start) / RATE, compared)
    return _Start(alone(replace(example, end=example.start + round(rounded(seconds, longest) * RATE))), before)


def _limits(note: Note) -> tuple[float, float]:
    """The most seconds of a note to compare, and the most that count of what is before it."""
    return (CRAWLING, LONGEST_CRAWL) if note.patch.crawls else (STARTING, LONGEST)


def rounded(seconds: float, longest: float = LONGEST) -> float:
    """About as many seconds, but one of a few numbers."""
    if seconds < SHORTEST / 2:
        return 0.0
    steps = max(round(math.log(seconds / SHORTEST, STEP)), 0)
    return min(SHORTEST * STEP ** steps, longest)


def _alike(starts: Iterable[_Start]) -> dict[_Start, Before | None]:
    """What to play before each start: the same for as many as possible, and nothing if you hardly hear it."""
    by_patches: dict[tuple[Patch, Patch | None], Counter[_Start]] = {}  # its own, and the one before
    for start in starts:
        by_patches.setdefault((start.note.patch, start.before.patch), Counter())[start] += 1
    alike: dict[_Start, Before | None] = {}
    options: dict[Patch, list[Before | None]] = {}
    for (patch, _), same_patches in by_patches.items():
        if median(_apart(start, None) for start in same_patches.elements()) <= 1:
            alike |= dict.fromkeys(same_patches)
            continue
        known = options.setdefault(patch, [None])
        for start, _ in same_patches.most_common():
            alike[start] = min(known, key=lambda before: _apart(start, before))
            if _apart(start, alike[start]) > DIFFERENT:
                alike[start] = start.before
                known.append(start.before)
    return alike


def _apart(start: _Start, before: Before | None) -> float:
    """How different its tone or volume is with something else before it. Above 1 it clearly is."""
    sounds = _heard(start.note, start.before), _heard(start.note, before)
    return max(tone_apart(*sounds) / CLEARLY_DIFFERENT, volume_apart(*sounds))


@cache
def _heard(note: Note, before: Before | None) -> np.ndarray:
    seconds = note.end / RATE
    return render_note(replace(note, before=before), seconds, seconds)
