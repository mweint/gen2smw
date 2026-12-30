"""Let notes that change while they're held share a recording, or split them.

What a game does right after a note's start, like a sweep, stays in its recording. But a recording can only loop after
the last change. So where a note changes after it has been steady for a while, it goes on as another note, without a new
attack. If many notes get louder or softer in the same way, that's also in their recording.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import cache
from itertools import pairwise

import numpy as np

from gen2smw.emulator import SNES_RATE, render_note
from gen2smw.instruments.carried import rounded
from gen2smw.instruments.listen import alone, tone_apart
from gen2smw.instruments.square import is_square
from gen2smw.instruments.tuning import far_slides
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.held_sound import Change, Volumes
from gen2smw.reading.song import Voices
from gen2smw.reading.vgm import FRAME, RATE

STEADY = 0.3 * RATE  # log steps without a change, after which it's worth it to go on with another note
SHORTEST = 0.05 * RATE  # what is left of a note after a change, or else you don't hear that
SAME_TIME = 1.2 * FRAME  # how much sooner or later a change can come in another note that has the same
COMPARED = 0.1  # seconds; how long a change has to be heard
CLEARLY_DIFFERENT = 2.5  # dB that the tone is off there without it
FAINTEST = 30  # dB below the loudest part of a note; it doesn't matter how something softer sounds
SINCE_STEP = RATE // 10  # log steps that `since` is rounded to if it can't be one of a few numbers
SAME_START = 1.5  # dB that a new attack may be off for a note to have one
SHARED_BY = 4  # notes that get louder and softer in the same way, for that to be in their recording
SAME_VOLUME = 1  # step of a note's attenuation


def split_changes(voices: Voices) -> Voices:
    """The same voices, where a note only changes its instrument if that has to be in its recording."""
    changing = [sound for sounds in voices.values() for sound in sounds
                if isinstance(sound, Note) and not is_square(sound) and (sound.changes or far_slides(sound.pitches))]
    alike = _at_the_same_times(changing)
    heard = {full: _heard_changes(full) for full in set(alike.values())}
    parts = {note: [*_parts(_with_changes(note, heard[alike[note]]))] for note in changing}
    split = {voice: [part for sound in sounds for part in parts.get(sound, [sound])]
             for voice, sounds in voices.items()}
    recorded = _with_volumes([sound for sounds in split.values() for sound in sounds
                              if isinstance(sound, Note) and not is_square(sound) and not sound.since])
    return {voice: [recorded.get(sound, sound) for sound in sounds] for voice, sounds in split.items()}


def with_all_changes(notes: list[Note]) -> dict[Note, tuple[Change, ...]]:
    """What each note's instrument changes to in the longest one of those that it can share a recording with."""
    by_start: dict[tuple, list[Note]] = {}
    for note in notes:
        by_start.setdefault((note.patch, note.since), []).append(note)
    all_changes = {}
    for same_start in by_start.values():
        longest_steady = max((note.end - note.start for note in same_start if not note.changes), default=0)
        known: list[tuple[Change, ...]] = []
        for note in sorted(same_start, key=lambda note: len(note.changes), reverse=True):
            # A note that is let go before the first change also has the instrument of longer ones that never change.
            held = note.since + (note.end - note.start if note.changes else longest_steady)
            mine = _without_pitches(note.changes)
            all_changes[note] = next((changes for changes in known if changes[:len(mine)] == mine
                                      and (len(changes) == len(mine) or changes[len(mine)].after >= held)), mine)
            known.append(all_changes[note])
    return all_changes


def _without_pitches(changes: tuple[Change, ...]) -> tuple[Change, ...]:
    """The changes without what isn't the same in a higher note."""
    return tuple(change._replace(operator_pitches=()) for change in changes)


def _at_the_same_times(notes: list[Note]) -> dict[Note, Note]:
    """For each note, the longest one that changes in the same way."""
    known: dict[tuple, list[Note]] = {}
    alike = {}
    for note in sorted(notes, key=lambda note: (len(note.changes), note.end - note.start), reverse=True):
        same_start = known.setdefault((note.patch, note.lfo), [])
        alike[note] = next((other for other in same_start if _is_start_of(note, other)), note)
        if alike[note] is note:
            same_start.append(note)
    return alike


def _is_start_of(note: Note, other: Note) -> bool:
    """Whether one note changes like another one until it's let go."""
    count = len(note.changes)
    after = other.changes[count].after if count < len(other.changes) else np.inf
    return after >= note.end - note.start - SAME_TIME and all(
        mine._replace(after=0, operator_pitches=()) == theirs._replace(after=0, operator_pitches=())
        and abs(mine.after - theirs.after) <= SAME_TIME for mine, theirs in zip(note.changes, other.changes))


def _with_changes(note: Note, changes: tuple[Change, ...]) -> Note:
    """The note with only those of its changes that are among these, at the same times."""
    kept = [(mine, theirs.after) for theirs in changes
            for mine in note.changes if mine.patch == theirs.patch and abs(mine.after - theirs.after) <= SAME_TIME]
    return replace(note, changes=tuple(dict.fromkeys(mine._replace(after=after) for mine, after in kept)))


def _heard_changes(note: Note) -> tuple[Change, ...]:
    """The changes of a note without those that you can't tell from the sound before. Some that are close together count
    as one."""
    kept, held = note.changes, note.end - note.start
    for together in _close_together(note):
        without = tuple(change for change in kept if change not in together)
        if together[0].after > held - SHORTEST or _most_apart(alone(replace(note, changes=kept)),
                                                              alone(replace(note, changes=without))
                                                              ) < CLEARLY_DIFFERENT:
            kept = without
    return kept


def _close_together(note: Note) -> list[tuple[Change, ...]]:
    """The changes of a note, split where it's steady for a while."""
    groups: list[list[Change]] = []
    last = note.since
    for change in note.changes:
        if not groups or change.after - last >= STEADY:
            groups.append([])
        groups[-1].append(change)
        last = change.after
    return [tuple(group) for group in groups]


def _most_apart(note: Note, other: Note) -> float:
    """How many dB the tone of two notes is apart where it's the most different."""
    wave, other_wave = _held(note), _held(other)
    size = round(COMPARED * SNES_RATE)
    peak = max(abs(wave).max(), abs(other_wave).max()) * 10 ** (-FAINTEST / 20)
    parts = [slice(start, start + size) for start in range(0, max(len(wave) - size // 2, 1), size)]
    return max((tone_apart(wave[part], other_wave[part]) for part in parts
                if max(abs(wave[part]).max(), abs(other_wave[part]).max()) > peak), default=0.0)


@cache
def _held(note: Note) -> np.ndarray:
    """The sound of a note until it's let go."""
    seconds = (note.end - note.start) / RATE
    return render_note(note, seconds, seconds)


def _parts(note: Note) -> Iterator[Note]:
    """The note as several ones, if it's steady for a while before it changes, or slides too far for AddmusicK."""
    starts = {group[0].after for group in _close_together(note) if group[0].after - note.since >= STEADY}
    starts |= {time - note.start + note.since for time in far_slides(note.pitches)}
    bounds = [note.since, *sorted(starts), note.since + note.end - note.start]
    for start, end in pairwise(bounds):
        part = note.held_on(note.start + start - note.since, note.start + end - note.since)
        if end != bounds[-1]:
            part = replace(part, cut=part.end)
        yield part if start == note.since else _going_on(note, part)


def _going_on(note: Note, part: Note) -> Note:
    """A later part of a note as one that others can share a recording with."""
    first = [change for change in note.instruments if change.after < part.since][-1]
    changes = [change for change in part.changes if change.after >= part.since]
    if changes and changes[0].after == part.since and not changes[0].struck and (
            changes[0].patch.has_same_envelopes(first.patch)):
        first, *changes = changes  # it sounds the same if the note had that from the start
    part = replace(part, patch=first.patch, lfo=first.lfo, operator_pitches=first.operator_pitches,
                   changes=tuple(changes), strikes_again=True)
    options = [_moved(part, round(rounded(part.since / RATE) * RATE))]
    if not part.changes:
        options.insert(0, replace(part, since=0, before=None))
    return next((option for option in options if _sounds_like(option, part)),
                _moved(part, round(part.since / SINCE_STEP) * SINCE_STEP))


def _moved(part: Note, since: int) -> Note:
    """The same if the key was already on for another while when it starts."""
    changes = tuple(change._replace(after=change.after - part.since + since) for change in part.changes)
    return replace(part, since=since, changes=changes)


def _sounds_like(part: Note, original: Note) -> bool:
    """Whether a part of a note starts like another one. If it gets loud slowly, all of it has to be the same."""
    length = part.end - part.start
    end = part.start + round(length if part.patch.crawls else min(length, STEADY))
    return _most_apart(*(alone(replace(one, end=end)).without("tremolo") for one in (part, original))) < SAME_START


def _with_volumes(notes: list[Note]) -> dict[Note, Note]:
    """The notes that get louder and softer like enough others, with that in their recording."""
    by_sound: dict[tuple, list[Note]] = {}
    for note in notes:
        by_sound.setdefault((note.patch, note.lfo, _without_pitches(note.changes)), []).append(note)
    recorded = {}
    for same_sound in by_sound.values():
        longest_steady = max((note.end - note.start for note in same_sound if not note.volumes), default=0)
        left = sorted((note for note in same_sound if note.volumes), key=lambda note: note.end - note.start, reverse=True)
        while left:
            full = left[0]
            alike = [note for note in left if _gets_louder_like(note, full)]
            left = [note for note in left if note not in alike]
            if len(alike) < SHARED_BY:
                continue
            if longest_steady <= full.volumes[1][0] + SAME_TIME:
                alike += [note for note in same_sound if not note.volumes]
            recorded |= {note: recording for note in alike if (recording := _with_volumes_of(note, full))}
    return recorded


def _gets_louder_like(note: Note, full: Note) -> bool:
    """Whether a note changes its volume like the start of another one."""
    times = np.arange(0, note.end - note.start, FRAME / 2)
    mine, theirs = _softer_at(note.volumes, times), _softer_at(full.volumes, times[:, None] + [-SAME_TIME, 0, SAME_TIME])
    off = mine - mine[0] + theirs[0, 1]
    return bool(((theirs.min(axis=1) - SAME_VOLUME <= off) & (off <= theirs.max(axis=1) + SAME_VOLUME)).all())


def _softer_at(volumes: Volumes, times: np.ndarray) -> np.ndarray:
    starts, steps = np.array(volumes).T
    return steps[np.searchsorted(starts, times, "right").clip(1) - 1]


def _with_volumes_of(note: Note, full: Note) -> Note | None:
    """A note that gets louder and softer like another one, with that in its recording, if the chip can play that."""
    first = note.volumes[0][1] if note.volumes else 0
    loudest = note.attenuation + first - full.volumes[0][1]
    if loudest < 0:
        return None
    volumes = dict(full.volumes)
    changes, sound, softer = [], note.instruments[0], full.volumes[0][1]
    by_time = {change.after: change for change in note.instruments}
    for after in sorted({*by_time, *volumes}):
        if after >= note.end - note.start:
            break
        sound, softer = by_time.get(after, sound._replace(struck=0)), volumes.get(after, softer)
        changes.append(sound._replace(after=after, softer=softer))
    return replace(note, attenuation=loudest, volumes=(), changes=tuple(changes))
