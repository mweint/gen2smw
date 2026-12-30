"""When each tick of a song comes: how fast it is, or where it changes its tempo."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from itertools import groupby, pairwise
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.instrument import Played
from gen2smw.reading import vgm
from gen2smw.reading.song import Song, is_struck
from gen2smw.score.notation import QUARTER, SIXTEENTH
from gen2smw.score.tempo import count_sixteenths, share_in_tempo, time_sixteenths
from gen2smw.score.tempo_changes import OTHER, Tempo, find_tempos

EIGHTH = QUARTER // 2
LIKELY = 0.5  # how well a tempo has to fit its notes if there are several
MOST = 0.75  # how much of a song has to fit its tempo, or its tempos, or else it has none
FEW = 64  # notes; almost any tempo fits fewer than these well enough


class Stretch(NamedTuple):
    """A part of the song that has one tempo."""

    start: int  # tick
    seconds: float  # when it starts
    tick: float  # how long one is, in seconds
    has_beat: bool = True  # or else its notes can be anywhere


@dataclass(frozen=True)
class Clock:
    """The song's tempos, first to last. If it changes them and loops, the loop's come a second time after its end."""

    stretches: tuple[Stretch, ...]
    frame: float  # how long the game's are, in seconds
    looped: int = 0  # how many ticks are looped, or 0 if the song ends

    @property
    def changes(self) -> list[int]:
        """The ticks where another tempo starts."""
        return [stretch.start for stretch in self.stretches[1:]]

    @property
    def has_beat(self) -> bool:
        return any(stretch.has_beat for stretch in self.stretches)

    @property
    def shortest_tick(self) -> float:
        return min(stretch.tick for stretch in self.stretches)

    def stretch_at(self, tick: int) -> Stretch:
        return next(stretch for stretch in reversed(self.stretches) if stretch.start <= tick)

    def divide(self, played: Played) -> Iterator[tuple[Stretch, Played]]:
        """The sounds of every stretch that has any. The first ones of a stretch can start a bit sooner than others."""
        begins = [-math.inf, *(stretch.seconds - self.frame / 2 for stretch in self.stretches[1:]), math.inf]
        for stretch, (begin, end) in zip(self.stretches, pairwise(begins)):
            sounds = {channel: [(sound, number) for sound, number in same_channel
                                if begin <= sound.start / vgm.RATE < end] for channel, same_channel in played.items()}
            if any(sounds.values()):
                yield stretch, sounds

    def ticks(self, start: int, seconds: float) -> float:
        """How many ticks there are in some time from a tick on."""
        ticks = 0
        for stretch, end in zip(self.stretches, [*self.changes, math.inf]):
            left = max(end - start - ticks, 0)
            if seconds / stretch.tick <= left:
                break
            ticks += left
            seconds -= left * stretch.tick
        return ticks + seconds / stretch.tick

    def seconds(self, start: int, count: int) -> np.ndarray:
        """When each of the ticks from some tick on comes, in seconds after that one."""
        ticks = np.arange(count)
        seconds = ticks * self.stretch_at(start).tick
        for before, after in pairwise(self.stretches):
            if after.start > start:
                seconds += np.maximum(ticks - (after.start - start), 0) * (after.tick - before.tick)
        return seconds


def find_clock(song: Song, played: Played) -> Clock:
    """Find the song's tempo, or the ones that it changes between.

    If it has none, it gets a steady one that suits it best, without a beat. Every note is within a frame of some tick
    anyway.
    """
    starts = sorted(sound.start for sounds in played.values() for sound, _ in sounds if is_struck(sound))
    loop = (0.0, None) if song.loop is None else (song.loop, song.seconds - song.loop)
    return _find_clock(tuple(starts), *loop, song.frame)


@cache  # because a song is written again if its samples don't fit
def _find_clock(starts: tuple[int, ...], loop: float, length: float | None, frame: int) -> Clock:
    """The clock for notes that start at these log steps. The `loop` and its `length` are in seconds."""
    starts, frame = np.array(starts) / frame, frame / vgm.RATE
    length = None if length is None else length / frame
    steady, share = _steady_clock(starts, length, frame)
    if share == 1 and len(starts) >= FEW:
        return steady
    tempos, again = _tempos(starts, length, loop / frame)
    if len(tempos) < 2 or _share_that_fits(tempos, starts[-1] if length is None else again + length) < MOST:
        return steady
    good = [tempo.sixteenth for tempo in tempos if tempo.fit >= LIKELY]
    # A part without a beat isn't a reason to leave the song's tempo.
    if share >= MOST and max(good) / min(good) < 1 + OTHER:
        return steady
    return _changing_clock(tempos, again, length, frame)


def _steady_clock(starts: np.ndarray, length: float | None, frame: float) -> tuple[Clock, float]:
    """The clock with one tempo that fits best, and how much of the song is in it. `length` is the loop's, in frames."""
    if length is None:
        (sixteenth, is_clear), looped = time_sixteenths(starts), 0
    else:
        count, is_clear = count_sixteenths(starts, length)
        sixteenth, looped = length / count, count * SIXTEENTH
    share = share_in_tempo(starts, sixteenth) if is_clear else 0.0
    return Clock((Stretch(0, 0.0, sixteenth * frame / SIXTEENTH, share >= MOST),), frame, looped), share


def _tempos(starts: np.ndarray, length: float | None, loop: float) -> tuple[list[Tempo], float]:
    """The tempos that fit best, up to where a note of the loop comes again, and when that is the first time.

    All times are in frames, also where the `loop` starts. How long a tempo lasts shows exactly how fast it is, so the
    last one has to end on a note too. That one has to be on an eighth, and only the tempos show which notes are.
    There are no tempos if the song can't be divided like that, or if its notes don't fit any.
    """
    if length is None:
        return _steadied(find_tempos(starts, None)), 0.0
    looped = starts[starts >= loop - 0.5]
    again, tried = float(looped[0]), set()
    while again not in tried:
        tried.add(again)
        tempos = _steadied(find_tempos(np.append(starts, looped[looped < again] + length), again + length))
        on_eighth = [start for start in looped.tolist() if tempos and _off_eighth(start, tempos) <= 1]
        if again in on_eighth:
            return tempos, again
        again = min(on_eighth, default=again)
    return [], again


def _steadied(tempos: list[Tempo]) -> list[Tempo]:
    """The tempos, but where the notes don't fit any, the one before goes on. At the start, it's the one after that."""
    good = [tempo.sixteenth for tempo in tempos if tempo.fit >= LIKELY]
    if not good:
        return []
    usual, steadied = good[0], []
    for fits, part in groupby(tempos, key=lambda tempo: tempo.fit >= LIKELY):
        same = [*part]
        if fits:
            usual = same[-1].sixteenth
            steadied += same
        elif not same[-1].eighths:  # up to the end of the song
            steadied.append(Tempo(same[0].start, usual, 0, 0.0))
        else:
            length = sum(2 * tempo.eighths * tempo.sixteenth for tempo in same)
            eighths = max(round(length / (2 * usual)), 1)
            steadied.append(Tempo(same[0].start, length / (2 * eighths), eighths, 0.0))
    return steadied


def _share_that_fits(tempos: list[Tempo], end: float) -> float:
    """How much of the time up to the end of the song is in a tempo that fits its notes."""
    ends = [*(tempo.start for tempo in tempos[1:]), end]
    fitting = sum(until - tempo.start for tempo, until in zip(tempos, ends) if tempo.fit >= LIKELY)
    return fitting / (end - tempos[0].start)


def _tempo_at(start: float, tempos: list[Tempo]) -> Tempo:
    return next((tempo for tempo in reversed(tempos) if tempo.start <= start), tempos[0])


def _off_eighth(start: float, tempos: list[Tempo]) -> float:
    """How many frames a note is away from an eighth."""
    tempo = _tempo_at(start, tempos)
    eighths = (start - tempo.start) / (2 * tempo.sixteenth)
    return abs(eighths - round(eighths)) * 2 * tempo.sixteenth


def _stretches(tempos: list[Tempo], frame: float) -> Iterator[Stretch]:
    start = 0
    for tempo in tempos:
        yield Stretch(start, tempo.start * frame, tempo.sixteenth * frame / SIXTEENTH, tempo.fit >= LIKELY)
        start += tempo.eighths * EIGHTH


def _changing_clock(tempos: list[Tempo], again: float, length: float | None, frame: float) -> Clock:
    """The clock with these tempos. If the song loops, the last one ends where the note at `again` comes again.

    All times but `frame` are in frames, as is the `length` of the loop.
    """
    stretches = [*_stretches(tempos, frame)]
    if length is None:
        return Clock(tuple(stretches), frame)
    first = _tempo_at(again, tempos)
    begin = stretches[tempos.index(first)]
    loop = begin.start + EIGHTH * round((again - first.start) / (2 * first.sixteenth))
    end = stretches[-1].start + tempos[-1].eighths * EIGHTH
    looped = [begin._replace(start=loop, seconds=again * frame),
              *(stretch for stretch in stretches if stretch.start > loop)]
    later = [stretch._replace(start=stretch.start + turn * (end - loop), seconds=stretch.seconds + turn * length * frame)
             for turn in (1, 2) for stretch in looped]
    return Clock((*stretches, *later), frame, end - loop)
