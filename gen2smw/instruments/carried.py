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
from gen2smw.instruments.listen import alone, tone_apart
from gen2smw.reading.fm_notes import Before, Note
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.song import Sound, Voices
from gen2smw.reading.vgm import RATE
from gen2smw.reading.ym2612 import Patch

CLEARLY_DIFFERENT = 6  # dB that the usual note of a patch has to be off for this to be worth another sample
DIFFERENT = 5  # dB that each note may be off then
STARTING, CRAWLING = 0.2, 2.56  # seconds of a note to compare, and of one that gets loud very slowly
SHORTEST, STEP, LONGEST = 0.02, 2, 1.28  # seconds are rounded to SHORTEST or a STEP times as long, up to LONGEST
LONGEST_CRAWL = 5.12  # the same for a note that gets loud very slowly


class _Start(NamedTuple):
    note: Note  # only as long as its start
    before: Before


def carry_over(voices: Voices) -> Voices:
    """The same voices, where a note knows what was before it if you hear that."""
    pairs = {note: earlier for sounds in voices.values() for earlier, note in pairwise(sounds)
             if _may_go_on(earlier, note)}
    examples = {(note.patch, note.octave): note for note in pairs}
    starts = {note: _start(note, earlier, examples[note.patch, note.octave]) for note, earlier in pairs.items()}
    alike = _alike(starts.values())
    return {voice: [replace(sound, before=alike[starts[sound]]) if sound in starts else sound for sound in sounds]
            for voice, sounds in voices.items()}


def _may_go_on(earlier: Sound, note: Sound) -> bool:
    return (isinstance(earlier, Note) and isinstance(note, Note) and earlier.patch == note.patch
            and not isinstance(note.patch, SquarePatch) and note.patch.has_slow_attack)


def _start(note: Note, earlier: Note, example: Note) -> _Start:
    """The start of a note, played at the pitch of the `example`."""
    compared, longest = (CRAWLING, LONGEST_CRAWL) if note.patch.crawls else (STARTING, LONGEST)
    seconds = min((note.end - note.start) / RATE, compared)
    before = Before(rounded((earlier.end - earlier.start) / RATE, longest),
                    rounded((note.start - earlier.end) / RATE, longest))
    return _Start(alone(replace(example, end=example.start + round(rounded(seconds, longest) * RATE))), before)


def rounded(seconds: float, longest: float = LONGEST) -> float:
    """About as many seconds, but one of a few numbers."""
    if seconds < SHORTEST / 2:
        return 0.0
    steps = max(round(math.log(seconds / SHORTEST, STEP)), 0)
    return min(SHORTEST * STEP ** steps, longest)


def _alike(starts: Iterable[_Start]) -> dict[_Start, Before | None]:
    """What to play before each start: the same for as many as possible, and nothing if you hardly hear it."""
    by_patch: dict[Patch, Counter[_Start]] = {}
    for start in starts:
        by_patch.setdefault(start.note.patch, Counter())[start] += 1
    alike = {}
    for same_patch in by_patch.values():
        options: list[Before | None] = [None]
        if median(_apart(start, None) for start in same_patch.elements()) <= CLEARLY_DIFFERENT:
            alike |= dict.fromkeys(same_patch)
            continue
        for start, _ in same_patch.most_common():
            alike[start] = min(options, key=lambda before: _apart(start, before))
            if _apart(start, alike[start]) > DIFFERENT:
                alike[start] = start.before
                options.append(start.before)
    return alike


def _apart(start: _Start, before: Before | None) -> float:
    """How different it sounds with something else before it."""
    return tone_apart(_heard(start.note, start.before), _heard(start.note, before))


@cache
def _heard(note: Note, before: Before | None) -> np.ndarray:
    seconds = note.end / RATE
    return render_note(replace(note, before=before), seconds, seconds)
