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
from gen2smw.song_file.codes import AT_KEY_ON
from gen2smw.song_file.song_facts import VIBRATO_OFF, SongFacts

# Milliseconds that AddmusicK needs for these on one tick, as measured in ports
EACH_TICK, CHANNEL = 0.8, 0.35  # whatever is played
NOTE = 0.9
VIBRATO, TREMOLO = 0.4, 0.35  # on every tick of a note
CODE = 0.15  # to run one, whatever is in it
COMMANDS = {"@": 0.7, "v": 0.15, "y": 0.15, "$DE": 0.2, "$DF": 0.1, "$E5": 0.2, "$FD": 0.1, "$E8": 0.4, "$ED": 0.9,
            "$EE": 0.15, "$F4": 0.9, "$FA": 0.2, "(!": 0.25}  # by how they start; o and q take no time
LATEST = 2  # ticks
SELDOM = 4.0  # seconds; if it's longer than that until AddmusicK leaves out the next tick, you don't hear it


def late_channels(song: SongFacts, score: Score, words: dict[str, str]) -> list[int]:
    """How many ticks each channel has to be late, which is 0 for all of them if AddmusicK can keep up without that.

    They're late in the loop of the song, or in all of a song that ends. One is always on time, so the loop doesn't get
    longer. `words` has the commands that the instruments' names stand for.
    """
    tick = 1000 * tick_seconds(max([score.tempo, *(change.tempo for change in score.tempo_changes)]))
    channels = [loop or intro for intro, loop in map(song.intro_and_loop, song.channels)]
    work = [_work(song, parts, words) for parts in channels]
    each = EACH_TICK + CHANNEL * len(channels)
    late = [0] * len(channels)
    if not _is_uneven(each + sum(work), tick):
        return late

    def behind(late: list[int]) -> float:
        return _behind(each + sum(map(np.roll, work, late)), tick)

    able = [number for number, parts in enumerate(channels) if _can_be_late(song, parts)]
    while True:  # as long as it helps to change one more channel
        others = [other for number in able for ticks in range(LATEST + 1)
                  if not all(other := [*late[:number], ticks, *late[number + 1:]])]
        best = min(others, key=behind, default=late)
        if behind(best) >= behind(late):
            return late
        late = best


def _work(song: SongFacts, parts: Parts, words: dict[str, str]) -> np.ndarray:
    """What a channel needs on each tick, in ms."""
    steps = [step for step in steps_in(parts) if not step.is_skip]
    work, start, before = np.zeros(sum(step.ticks for step in steps)), 0, None
    for step in steps:
        end = start + step.ticks
        if step.event:
            number, vibrato, _ = song.preset_of(step.event)
            name = words[song.names[number]] if before is None or number != before.instrument else ""
            work[start] += NOTE + _time(name) + _codes_at_key_on(song, number)
            if vibrato not in name and (before is None or vibrato != before.vibrato):
                work[start] += _time(vibrato)
            work[start:end] += VIBRATO * (vibrato != VIBRATO_OFF) + TREMOLO * bool(song.instruments[number].tremolo)
            before = song.preset_after(step.event)
        start = end
    return work


def _codes_at_key_on(song: SongFacts, number: int) -> float:
    """What AddmusicK needs for the codes that it runs when a note of an instrument starts, in ms."""
    return sum(CODE + _time(code.commands) for code in song.codes[number] if code.when == str(AT_KEY_ON))


def _time(commands: str) -> float:
    """What AddmusicK needs for these commands, in ms."""
    return sum(time for command in commands.split() for start, time in COMMANDS.items() if command.startswith(start))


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
