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
from gen2smw.song_file.song_facts import VIBRATO_OFF, SongFacts

# Milliseconds that AddmusicK needs for these on one tick, as measured in ports
EACH_TICK = 3.5  # whatever is played
NOTE = 0.9
OTHER_INSTRUMENT, OTHER_VIBRATO = 1.7, 0.5
CODE = 0.8  # that runs when a note starts
VIBRATO, TREMOLO = 0.4, 0.35  # on every tick of a note
LATEST = 2  # ticks
SELDOM = 4.0  # seconds; if it's longer than that until AddmusicK leaves out the next tick, you don't hear it


def late_channels(song: SongFacts, score: Score) -> list[int]:
    """How many ticks each channel has to be late, which is 0 for all of them if AddmusicK can keep up without that.

    They're late in the loop of the song, or in all of a song that ends. One is always on time, so the loop doesn't get
    longer.
    """
    tick = 1000 * tick_seconds(max([score.tempo, *(change.tempo for change in score.tempo_changes)]))
    channels = [loop or intro for intro, loop in map(song.intro_and_loop, song.channels)]
    work = [_work(song, parts) for parts in channels]
    late = [0] * len(channels)
    if not _is_uneven(EACH_TICK + sum(work), tick):
        return late

    def behind(late: list[int]) -> float:
        return _behind(EACH_TICK + sum(map(np.roll, work, late)), tick)

    able = [number for number, parts in enumerate(channels) if _can_be_late(song, parts)]
    while True:  # as long as it helps to change one more channel
        others = [other for number in able for ticks in range(LATEST + 1)
                  if not all(other := [*late[:number], ticks, *late[number + 1:]])]
        best = min(others, key=behind, default=late)
        if behind(best) >= behind(late):
            return late
        late = best


def _work(song: SongFacts, parts: Parts) -> np.ndarray:
    """What a channel needs on each tick, in ms."""
    steps = [step for step in steps_in(parts) if not step.is_skip]
    work, start, before = np.zeros(sum(step.ticks for step in steps)), 0, None
    for step in steps:
        end = start + step.ticks
        if step.event:
            number, vibrato, _ = song.preset_of(step.event)
            work[start] += NOTE + CODE * bool(song.codes[number])
            if before is None or number != before.instrument:
                work[start] += OTHER_INSTRUMENT
            elif vibrato != before.vibrato:
                work[start] += OTHER_VIBRATO
            work[start:end] += VIBRATO * (vibrato != VIBRATO_OFF) + TREMOLO * bool(song.instruments[number].tremolo)
            before = song.preset_after(step.event)
        start = end
    return work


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
    first, last = (steps := steps_in(parts))[0], steps[-1]
    fades = last.event and song.instruments[last.event.instrument].release
    return not first.hold and not (fades and not first.event)
