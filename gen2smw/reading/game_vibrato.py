"""Tell the vibrato that a game makes itself from the other ways its notes bend."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from gen2smw.reading import vibrato
from gen2smw.reading.fm_notes import Note, Pitches
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.vgm import FRAME, PAL_FRAME, RATE
from gen2smw.reading.vibrato import ROUNDING, Swing, Vibrato, Wave
from gen2smw.reading.ym2612 import Patch

FRAME_SPREAD = 0.2  # how much longer or shorter the game's own frames may be than the screen's
LONG_PATH = 30  # changes of pitch that show exactly how long a frame is
MOST_LONG_PATHS = 50  # that are looked at
SAME_CENTS, SAME_SHARE = 4, 0.3  # how much a vibrato may change so that more notes have the same: cents, or its depth


@dataclass(frozen=True)
class _Path:
    """A note's pitch on each frame of the game."""

    note: Note
    cents: np.ndarray  # from its first pitch
    first_change: float  # when the first frame after its start is, in log steps from there
    frame: float  # log steps

    def time(self, frames: float) -> int:
        """When some frame starts, in log steps."""
        return self.note.start + max(round(self.first_change + (frames - 1) * self.frame), 0)


class _Kind(NamedTuple):
    """Vibratos that can be the same command: of one instrument, and with or without another pitch before them."""

    patch: Patch | SquarePatch
    swing: Swing
    from_start: bool


class _Usual(NamedTuple):
    """The vibrato that stands for several of about the same depth."""

    cents: float
    center: float  # from the note's first pitch, or 0 if the note goes to the center before
    stands_for: frozenset[tuple[int, int]]  # the depths and centers


def with_vibrato(notes: list[Note]) -> list[Note]:
    """The notes with that vibrato, and without it in their pitches."""
    moving = [note.pitches for note in notes if len(note.pitches) > 1]
    if not moving:
        return notes
    frame = _frame_length(moving)
    paths = [_path(note, frame) for note in notes]
    waves = vibrato.find_waves([path.cents for path in paths])
    usual = _usual_vibratos(paths, waves)
    return [_with_waves(path, found, usual) if found else _with_that_of_others(path, usual)
            for path, found in zip(paths, waves)]


def _frame_length(moving: list[Pitches]) -> float:
    """How often the game changes a pitch, in log steps. Not every game does that as often as the screen's frames."""
    times = [np.array([time for time, _ in pitches[1:]], float) for pitches in moving]
    gaps = np.concatenate([np.diff(changes) for changes in times])
    usual = [gap for gap in gaps if FRAME * (1 - FRAME_SPREAD) < gap < PAL_FRAME * (1 + FRAME_SPREAD)]
    about = float(np.median(usual)) if usual else FRAME
    long = sorted((changes for changes in times if len(changes) >= LONG_PATH), key=len, reverse=True)[:MOST_LONG_PATHS]
    if not long:
        return about
    frames = about * np.linspace(0.99, 1.01, 401)
    regular = sum(abs(np.exp(2j * np.pi * changes / frames[:, None]).sum(axis=1)) for changes in long)
    return float(frames[np.argmax(regular)])


def _path(note: Note, frame: float) -> _Path:
    times, pitches = np.array(note.pitches).T
    after_start = times[1:] - note.start
    # When in a frame the pitch changes, averaged on a circle
    offset = float(np.angle(np.exp(2j * np.pi * after_start / frame).sum())) / (2 * np.pi) * frame
    changes = np.append(0, np.rint((after_start - offset) / frame))
    count = max(round((note.end - note.start - offset) / frame), int(changes[-1]) + 1)
    heard = np.searchsorted(changes, np.arange(count), "right") - 1
    return _Path(note, 1200 * np.log2(pitches[heard] / pitches[0]), frame + offset, frame)


def _usual_vibratos(paths: list[_Path], waves: list[list[Wave]]) -> dict[_Kind, list[_Usual]]:
    """As few vibratos as possible for all waves of each kind."""
    same_kind: dict[_Kind, list[Wave]] = {}
    for path, found in zip(paths, waves):
        for wave in found:
            same_kind.setdefault(_Kind(path.note.patch, wave.swing, wave.start == 0), []).append(wave)
    return {kind: [*_groups(kind, same)] for kind, same in same_kind.items()}


def _groups(kind: _Kind, waves: list[Wave]) -> Iterator[_Usual]:
    group: list[Wave] = []
    for wave in [*sorted(waves, key=lambda wave: wave.cents), None]:
        if group and (not wave or _apart(group[0], wave, kind) > 2 * max(SAME_CENTS, SAME_SHARE * group[0].cents)):
            centers = [one.center for one in group]
            yield _Usual(round((group[0].cents + group[-1].cents) / 2),
                         round((min(centers) + max(centers)) / 2) if kind.from_start else 0,
                         frozenset((round(one.cents), round(one.center)) for one in group))
            group = []
        if wave:
            group.append(wave)


def _apart(one: Wave | _Usual, other: Wave | _Usual, kind: _Kind) -> float:
    """How many cents apart two vibratos get at most."""
    return abs(one.cents - other.cents) + (abs(one.center - other.center) if kind.from_start else 0)


def _with_waves(path: _Path, waves: list[Wave], usual: dict[_Kind, list[_Usual]]) -> Note:
    """A note with these waves as vibrato, and with their centers as its pitches there."""
    own, later, center = None, [], 0.0
    steady = path.cents.copy()
    for before, wave, after in zip([None, *waves], waves, [*waves[1:], None]):
        kind = _Kind(path.note.patch, wave.swing, wave.start == 0)
        same = min(usual[kind], key=lambda one: _apart(one, wave, kind))
        if kind.from_start:
            center = wave.center
            own = Vibrato(_hz(path, wave.swing), same.cents, _wait(path, wave.swing), same.center)
            now = own._replace(wait=0.0, center=0.0)
        else:
            goes_on = before is not None and before.end == wave.start
            starts = path.time(wave.start) + (0 if goes_on else round(_wait(path, wave.swing) * RATE))
            now = Vibrato(_hz(path, wave.swing), same.cents)
            if not (goes_on and later and later[-1][1] == now):
                later.append((starts, now))
        later += [(path.time(frame), now) for frame in wave.restarts]
        held = steady[wave.start - 1] if wave.start else center
        steady[wave.start:wave.end] = held if abs(wave.center - held) <= ROUNDING else wave.center
        if wave.end < len(path.cents) and not (after and after.start == wave.end):
            later.append((path.time(wave.end), None))
    return replace(path.note, own_vibrato=own, later_vibratos=tuple(later), pitches=_pitches(path, steady - center))


def _with_that_of_others(path: _Path, usual: dict[_Kind, list[_Usual]]) -> Note:
    """A note that ends too soon to tell, with the vibrato that others have, if it could be that."""
    if abs(path.cents).max() <= ROUNDING:
        return path.note
    for kind, vibratos in usual.items():
        if kind.patch != path.note.patch or not kind.from_start:
            continue
        line = kind.swing.line(len(path.cents))
        for one in vibratos:
            if any(abs(path.cents - line * cents - center).max() <= SAME_CENTS for cents, center in one.stands_for):
                own = Vibrato(_hz(path, kind.swing), one.cents, _wait(path, kind.swing), one.center)
                return replace(path.note, own_vibrato=own, pitches=path.note.pitches[:1])
    return path.note


def _wait(path: _Path, swing: Swing) -> float:
    """Seconds from where a wave starts until it goes up through the middle. Each pitch lasts a frame."""
    return max(swing.lead + 0.5, 0) * path.frame / RATE


def _hz(path: _Path, swing: Swing) -> float:
    return RATE / path.frame / swing.turn


def _pitches(path: _Path, cents: np.ndarray) -> Pitches:
    """The pitches of a note that is so many cents from its first pitch on each frame."""
    changes = np.flatnonzero(np.diff(cents)) + 1
    return ((path.note.start, path.note.hz),
            *((path.time(int(frame)), path.note.hz * 2 ** float(cents[frame] / 1200)) for frame in changes))
