"""Find what is played several times in a row: phrases, whole sections, or something short that fills up bars.

Several notes that repeat again and again can also start and end anywhere, and whole bars on any bar line.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from gen2smw.loops.phrases import could_be_phrase
from gen2smw.loops.song_steps import Channel, SongSteps
from gen2smw.loops.steps import Step

ROLL = 4  # the most hits that are looped inside a beat
GOES_ON = 4  # times that several notes repeat, for at least a bar, until it's clear wherever that starts
BARS_GO_ON = 3  # the same for up to four whole bars


class Repeat(NamedTuple):
    size: int  # steps
    times: int


def find_repeats(song: SongSteps) -> list[list[Repeat]]:
    """For each step of the song, what repeats right away from there."""
    return [repeats for channel in song.channels for repeats in _channel_repeats(channel, song)]


def _channel_repeats(channel: Channel, song: SongSteps) -> list[list[Repeat]]:
    found: list[list[Repeat]] = [[] for _ in channel.steps]
    ids = np.array(song.ids[channel.start:channel.end])
    for size in range(1, len(ids) // 2 + 1):
        same = _steps_that_repeat(ids, size)
        can_repeat, rolls = _can_repeat(channel, size, song), _rolls(channel, size, song)
        goes_on = _goes_on(channel, size, same, song)
        for start in np.flatnonzero((same >= size) & (can_repeat | rolls | goes_on)).tolist():
            ticks = int(channel.ticks[start + size] - channel.ticks[start])
            times = int(same[start]) // size + 1
            if not can_repeat[start] and not rolls[start]:
                if times * ticks >= song.bar and not _is_covered(size, times, found[start]):
                    found[start].append(Repeat(size, times))
                continue
            is_roll = rolls[start] and ticks < song.beat and times % _times_to_end(song.beat, ticks) == 0
            if not is_roll and not can_repeat[start]:
                continue
            if not is_roll and ticks < song.half_bar:
                times -= times % _times_to_end(song.bar, ticks)
            if times > 1 and not _is_covered(size, times, found[start]):
                found[start].append(Repeat(size, times))
    return found


def _steps_that_repeat(ids: np.ndarray, size: int) -> np.ndarray:
    """From each step, how many in a row are the same as the ones `size` steps later."""
    places = np.arange(len(ids) - size)
    different = np.flatnonzero(np.append(ids[size:] != ids[:-size], True))
    return different[np.searchsorted(different, places)] - places


def _can_repeat(channel: Channel, size: int, song: SongSteps) -> np.ndarray:
    """Whether the next `size` steps from each one are a phrase, a section or shorter than half a bar."""
    start, end = channel.snapped[:-1 - size], channel.snapped[size:-1]
    length = channel.ticks[size:-1] - channel.ticks[:-1 - size]
    on_section_line = (start % song.four_bars == 0) | (end % song.four_bars == 0)
    section = (length % song.four_bars == 0) & on_section_line
    on_half_bar = start % song.half_bar == 0
    return section | on_half_bar & (could_be_phrase(start, end, song) | (end - start < song.half_bar))


def _goes_on(channel: Channel, size: int, same: np.ndarray, song: SongSteps) -> np.ndarray:
    """Whether the next `size` steps from each one are whole bars, or several notes in less than half, that go on for long.

    That only counts where it starts.
    """
    steps, start = channel.steps, channel.snapped[:-1 - size]
    length = channel.ticks[size:-1] - channel.ticks[:-1 - size]
    whole_bars = (start % song.bar == 0) & (length % song.bar == 0) & (length <= song.four_bars)
    fewest = np.where(whole_bars, BARS_GO_ON, GOES_ON)
    goes_on = (whole_bars | (length < song.half_bar)) & (same >= (fewest - 1) * size) & (np.append(0, same[:-1]) <= same)
    for place in np.flatnonzero(goes_on).tolist():
        notes = {step.event for step in steps[place:place + size]} - {None}
        goes_on[place] = bool(notes) if whole_bars[place] else steps[place].event is not None and len(notes) > 1
    return goes_on


def _rolls(channel: Channel, size: int, song: SongSteps) -> np.ndarray:
    """Whether the next `size` steps from each one are a roll that starts on a beat."""
    places = range(len(channel.steps) - size)
    if size > ROLL:
        return np.zeros(len(places), bool)
    on_beat = channel.snapped % song.beat == 0
    return np.array([on_beat[place] and _is_roll(channel.steps[place:place + size]) for place in places])


def _is_roll(steps: tuple[Step, ...]) -> bool:
    """Whether these are hits on different drums, right after each other."""
    return all(step.event for step in steps) and len({step.event.instrument for step in steps}) > 1


def _times_to_end(room: int, ticks: int) -> int:
    """How often something has to be played to end with a bar, or with a beat."""
    return math.lcm(ticks, room) // ticks


def _is_covered(size: int, times: int, shorter: list[Repeat]) -> bool:
    """Whether something shorter already repeats for as long."""
    return any(size % repeat.size == 0 and repeat.size * repeat.times >= size * times for repeat in shorter)
