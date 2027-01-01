"""Join drum hits that a log splits in two.

The tools that make logs smaller store each stretch of samples once, so in the middle of a hit the file can jump to
another place that has the same samples.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from itertools import pairwise

import numpy as np

from gen2smw.reading.vgm import FRAME, PAL_FRAME, UNHEARD, Run

HEAD = 64  # how much of a drum's start is enough to recognize it, in samples; the same goes for the end
UNHEARD_SAMPLES = UNHEARD // 5  # a sample takes about five log steps
SILENT_HEAD = 12  # a start that moves less than this is silence
QUIETEST = 3  # what moves less than this isn't heard
STRIKE = 16  # dB that a new hit rises by: in 36 songs what goes on rises by 10 at most, and a new drum by 23 or more
ON_FRAMES = 0.95  # 1 if all drums start at the same moment of a frame, 0 if they start at any


def mended(runs: Iterable[Run]) -> list[Run]:
    """The runs with every hit in one piece, but without those that are too short to hear."""
    runs = [run for run in runs if len(run.samples) >= UNHEARD_SAMPLES]
    goes_on = _goes_on_longer_elsewhere if _on_frames(runs) else _starts_nowhere_else
    joined: list[Run] = []
    for run in runs:
        if joined and _is_right_behind(run, joined[-1]) and goes_on(joined[-1], run, runs):
            before = joined.pop()
            run = Run(before.position, before.times + run.times, before.samples + run.samples)
        joined.append(run)
    return joined


def steps_per_sample(run: Run) -> float:
    """How many log steps a sample takes, leaving out the moments when the game was too busy to play any."""
    steps = np.diff(run.times)
    return float(steps[steps <= 2 * np.median(steps)].mean())


def is_heard(samples: Collection[int]) -> bool:
    """Whether a sound is long and loud enough to hear."""
    return len(samples) >= UNHEARD_SAMPLES and max(samples) - min(samples) >= QUIETEST


def _on_frames(runs: list[Run]) -> bool:
    """Whether the game only starts drums at the same moment of a frame. Then every jump there is a new hit."""
    starts = np.array([run.start for run in runs])
    return bool(runs) and any(abs(np.exp(2j * np.pi * starts / frame).mean()) > ON_FRAMES
                              for frame in (FRAME, PAL_FRAME))


def _is_right_behind(run: Run, before: Run) -> bool:
    return run.start - before.end <= UNHEARD


def _goes_on_longer_elsewhere(before: Run, run: Run, runs: list[Run]) -> bool:
    """Whether the first run is shorter than others from the same place, and another hit has both as one sound."""
    is_cut = any(other.position == before.position and len(other.samples) > len(before.samples) for other in runs)
    return is_cut and any(before.samples + run.samples[:HEAD] in other.samples for other in runs)


def _starts_nowhere_else(before: Run, run: Run, runs: list[Run]) -> bool:
    """Whether the second run only ever comes right behind the first one's end, which never goes on in another way.

    A drum is struck once and then fades, so what strikes again is another one.
    """
    if _loudest(run.samples) > _loudest(before.samples[-HEAD:]) + STRIKE:
        return False
    tail, head = before.samples[-HEAD:], run.samples[:HEAD]
    for last, other in pairwise([None, *runs]):
        if other.samples[:HEAD] == head and not (last and _is_right_behind(other, last)
                                                 and _ends_in(last.samples, tail)):
            return False
    # The log can leave out samples, but the pause is at least as long as those.
    room = HEAD + round((run.start - before.end) / steps_per_sample(before))
    after = [other.samples[end:end + room] for other in runs for end in _ends_of(tail, other.samples)]
    after = [sound for sound in after if len(sound) == room]
    return not after or any(head in sound for sound in after)


def _loudest(samples: bytearray) -> float:
    """How loud the loudest stretch as long as HEAD is, in dB."""
    wave = np.array(samples, float)
    stretches = [wave[start:start + HEAD] for start in range(0, max(len(wave) - HEAD, 0) + 1, HEAD // 2)]
    return 10 * np.log10(max(stretch.var() for stretch in stretches) + 1 / 12)  # and the noise of rounding to 8 bits


def _ends_in(sound: bytearray, tail: bytearray) -> bool:
    return sound.endswith(tail) or tail.endswith(sound)


def _ends_of(piece: bytearray, sound: bytearray) -> Iterator[int]:
    """Where a sound has just played the piece."""
    start = sound.find(piece)
    while start >= 0:
        yield start + len(piece)
        start = sound.find(piece, start + 1)
