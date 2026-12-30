"""Find the drum hits and their samples."""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from gen2smw.reading import ym2612
from gen2smw.reading.mending import HEAD, UNHEARD_SAMPLES, mended, steps_per_sample
from gen2smw.reading.vgm import RATE, SAMPLE, UNHEARD, Log, Run
from gen2smw.reading.ym2612 import Speakers

SILENT_HEAD = 12  # a start that moves less than this is silence
PIECE = 16  # how many samples to compare at once
SPEED_SLACK = 1.05  # hits whose speeds differ less than this have the same one


@dataclass(frozen=True)
class Hit:
    start: int
    end: int  # when the sample ends or the next hit cuts it off
    drum: int  # index into Drums.drums
    speed: float = 1.0  # compared to the drum's fastest hits
    speakers: Speakers = Speakers.BOTH


@dataclass(frozen=True)
class Drum:
    samples: bytes  # unsigned 8-bit
    rate: float  # how fast its fastest hits play them, in Hz


@dataclass(frozen=True)
class Drums:
    hits: tuple[Hit, ...]
    drums: tuple[Drum, ...]


def read(log: Log) -> Drums:
    """Find every hit and the drum it plays."""
    _check_all_are_stored(log)
    runs = _split(mended(log.runs))
    different, drum_of = _different_drums(runs)
    numbers = [drum_of[bytes(run.samples)] for run in runs]
    rates = _rates(runs, log.runs)
    fastest = [max(rate for rate, number in zip(rates, numbers) if number == drum) for drum in range(len(different))]
    panning = _panning(log)
    hits = [Hit(run.start, run.end, number, rate / fastest[number], _speakers(run, panning))
            for run, number, rate in zip(runs, numbers, rates)]
    return Drums(tuple(hit for hit in hits if hit.speakers), tuple(map(Drum, different, fastest)))


def _check_all_are_stored(log: Log) -> None:
    """Refuse drums that the file has no samples for. A few samples around a stored drum are only its edges."""
    played = [-math.inf, *(time for time, port, _, _ in log.commands if port == SAMPLE), math.inf]
    for time, port, register, value in log.commands:
        if (port, register) == (0, ym2612.DAC) and abs(value - 0x80) > 1:  # 0x80 is silence
            after = bisect.bisect_left(played, time)
            if min(time - played[after - 1], played[after] - time) > UNHEARD:
                raise ValueError(f"the drum at {time / RATE:.2f} s isn't stored as a sample, which isn't supported")


def _split(runs: list[Run]) -> list[Run]:
    """Split runs that hold more than one hit."""
    heads = {bytes(run.samples[:HEAD]) for run in runs}
    heads = {head for head in heads if max(head) - min(head) >= SILENT_HEAD}
    return [Run(run.position + first, run.times[first:after], run.samples[first:after])
            for run in runs for first, after in pairwise([*_hit_starts(bytes(run.samples), heads), len(run.samples)])]


def _hit_starts(samples: bytes, heads: set[bytes]) -> list[int]:
    """Where a drum starts in a run's samples."""
    starts = [0]
    for position in range(HEAD, len(samples)):
        if position - starts[-1] >= HEAD and samples[position:position + HEAD] in heads:
            starts.append(position)
    return starts


def _different_drums(runs: list[Run]) -> tuple[list[bytes], dict[bytes, int]]:
    """The samples of every drum, and the number of the drum for each hit's samples.

    Logs often hold several copies of a drum: cut short, starting late, or with samples missing.
    Those count as the same drum.
    """
    drums: list[bytes] = []
    drum_of: dict[bytes, int] = {}
    for samples in sorted({bytes(run.samples): None for run in runs}, key=len, reverse=True):
        drum = next((number for number, known in enumerate(drums) if _is_copy(samples, known)), len(drums))
        if drum == len(drums):
            drums.append(samples)
        drum_of[samples] = drum
    return drums, drum_of


def _is_copy(samples: bytes, known: bytes) -> bool:
    """Whether nearly all of a drum is at about the same place in a known one, going by every other piece."""
    starts = range(0, max(len(samples) - 2 * PIECE, 1), 2 * PIECE)
    found = 0
    for start in starts:
        piece = samples[start:start + PIECE]
        if known.find(piece, max(start - UNHEARD_SAMPLES, 0), start + PIECE + UNHEARD_SAMPLES) >= 0:
            found += 1
    return found > 0.9 * len(starts)


def _panning(log: Log) -> list[tuple[int, Speakers]]:
    """When the drums go to other speakers, and which. They're in both at first."""
    port, place = divmod(ym2612.DRUM_VOICE, 3)
    return [(-1, Speakers.BOTH), *((time, ym2612.read_speakers(value)) for time, at, register, value in log.commands
                                   if (at, register) == (port, ym2612.PANNING + place))]


def _speakers(run: Run, panning: list[tuple[int, Speakers]]) -> Speakers:
    """The speakers that a hit is in."""
    first, last = (bisect.bisect_right(panning, time, key=lambda change: change[0]) - 1
                   for time in (run.start + UNHEARD, run.end - UNHEARD))
    if len({speakers for _, speakers in panning[first:last + 1]}) > 1:
        raise ValueError(f"the drum at {run.start / RATE:.2f} s goes to another speaker, which isn't supported")
    return panning[first][1]


def _rates(hits: list[Run], runs: Iterable[Run]) -> list[float]:
    """How fast each hit plays its samples, in Hz. All hits of about the same speed get the same one."""
    speeds: list[list[tuple[float, float]]] = []  # the runs of each speed, as their usual and their average rates
    for rates in sorted((_usual_rate(run), _average_rate(run)) for run in runs if len(run.samples) >= UNHEARD_SAMPLES):
        if not speeds or rates[0] > speeds[-1][-1][0] * SPEED_SLACK:
            speeds.append([])
        speeds[-1].append(rates)
    usual = [_median(usual for usual, _ in speed) for speed in speeds]
    average = [_median(average for _, average in speed) for speed in speeds]
    return [average[_nearest(_usual_rate(hit), usual)] for hit in hits]


def _usual_rate(run: Run) -> float:
    return RATE / steps_per_sample(run)


def _average_rate(run: Run) -> float:
    return (len(run.samples) - 1) * RATE / (run.end - run.start)


def _median(rates: Iterable[float]) -> float:
    rates = sorted(rates)
    return rates[len(rates) // 2]


def _nearest(rate: float, rates: list[float]) -> int:
    return min(range(len(rates)), key=lambda i: abs(math.log(rates[i] / rate)))
