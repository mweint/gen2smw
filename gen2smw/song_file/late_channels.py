"""Find channels that have to start a bit late, so that AddmusicK has time for all of them.

AddmusicK runs on the SNES's sound chip. If several channels start notes with other instruments on the same tick, that
takes it longer than a tick. Once it's more than a tick behind, it leaves one out, and the rest of the song is late. You
hear that if it happens again and again. If some of the channels are one or two ticks late all the time, the work is
spread over those. That's too short to hear.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from gen2smw.loops.steps import Parts, steps_in
from gen2smw.score.notation import Score, tick_seconds
from gen2smw.song_file.codes import number_codes
from gen2smw.song_file.driver_time import CHANNEL, EACH_TICK, busy_times
from gen2smw.song_file.song_facts import SongFacts

LATEST = 2  # ticks
SELDOM = 4.0  # seconds; if it's longer than that until AddmusicK leaves out the next tick, you don't hear it


def late_channels(song: SongFacts, score: Score, channels: list[list[str]]) -> list[int]:
    """How many ticks each channel has to be late, which is 0 for all of them if AddmusicK can keep up without that.

    They're late in the loop of the song, or in all of a song that ends. One is always on time, so the loop doesn't get
    longer. `channels` are their lines, with the commands themselves instead of words.
    """
    tick = 1000 * tick_seconds(max([score.tempo, *(change.tempo for change in score.tempo_changes)]))
    codes = {str(number): commands for commands, number in number_codes(song.codes).items()}
    times = [channel[loop:] for channel, loop in busy_times(["\n".join(lines) for lines in channels], codes)]
    work = [np.pad(channel, (0, max(map(len, times)) - len(channel))) for channel in times]
    each = EACH_TICK + CHANNEL * len(channels)
    late = [0] * len(channels)
    if not _is_uneven(each + sum(work), tick):
        return late

    def behind(late: list[int]) -> float:
        return _behind(each + sum(map(np.roll, work, late)), tick)

    able = [number for number, parts in enumerate(song.channels) if _can_be_late(song, parts)]
    while True:  # as long as it helps to change one more channel
        others = [other for number in able for ticks in range(LATEST + 1)
                  if not all(other := [*late[:number], ticks, *late[number + 1:]])]
        best = min(others, key=behind, default=late)
        if behind(best) >= behind(late):
            return late
        late = best


def _behind(work: np.ndarray, tick: float) -> float:
    """How far AddmusicK would be more than a tick behind, for all ticks together, if it never left one out."""
    too_much = np.cumsum(work - tick)
    behind = too_much - np.minimum(np.minimum.accumulate(too_much), 0)
    return np.maximum(behind - tick, 0).sum()


def _is_uneven(work: np.ndarray, tick: float) -> bool:
    """Whether AddmusicK leaves out ticks more often than SELDOM."""
    behind, left_out = 0.0, []
    for number, needed in enumerate(work.tolist()):
        behind = max(behind + needed - tick, 0)
        if behind > tick:
            behind -= tick
            left_out.append(number * tick / 1000)
    return any(after - before < SELDOM for before, after in pairwise(left_out))


def _can_be_late(song: SongFacts, parts: Parts) -> bool:
    """Whether a channel can start with a rest, though the song goes back to its start a tick before the channel's end.

    A note that is held there can't stop. One that fades slowly at its end doesn't get to that, so another has to follow.
    """
    intro, loop = song.intro_and_loop(parts)
    first, *_, last = [*steps_in(loop or intro)] * 2
    fades = last.event and song.instruments[last.event.instrument].release
    return not first.hold and not (fades and not first.event)
