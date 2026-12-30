"""Find the drum hits and their samples."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

from gen2smw.reading.vgm import RATE, UNHEARD, Log, Run

# Counted in drum samples
HEAD = 64  # how much of a drum's start is enough to recognize it
UNHEARD_SAMPLES = UNHEARD // 5  # a sample takes about five log steps
PIECE = 16  # how much to compare at once

SILENT_HEAD = 12  # a head is silence if its lowest and highest sample are closer than this
SPEED_SLACK = 0.05  # allowed difference in playback speed between hits


@dataclass(frozen=True)
class Hit:
    start: int
    end: int  # when the sample ends or the next hit cuts it off
    drum: int  # index into Drums.samples


@dataclass(frozen=True)
class Drums:
    hits: tuple[Hit, ...]
    samples: tuple[bytes, ...]  # each drum's, unsigned 8-bit
    rate: float  # Hz


def read(log: Log) -> Drums:
    """Find every hit and the drum it plays."""
    runs = _split(_mended(log), log.samples)
    drums, drum_at = _different_drums(runs, log.samples)
    hits = tuple(Hit(run.start, run.end, drum_at[run.position, run.count]) for run in runs)
    return Drums(hits, tuple(drums), _rate(log.runs))


def _mended(log: Log) -> list[Run]:
    """Join hits that the log splits in two."""
    longest: Counter[int] = Counter()  # by position
    for run in log.runs:
        longest[run.position] = max(longest[run.position], run.count)

    mended: list[Run] = []
    for run in log.runs:
        if run.count < UNHEARD_SAMPLES:
            continue
        joined = None
        if mended and mended[-1].count < longest[mended[-1].position]:
            joined = _joined(mended[-1], run, log.samples)
        if joined:
            mended[-1] = joined
        else:
            mended.append(run)
    return mended


def _joined(before: Run, run: Run, log_samples: bytes) -> Run | None:
    """Both runs as one, if they follow each other in time and are in one piece somewhere in the log."""
    if run.start - before.end > UNHEARD:
        return None
    position = log_samples.find(_samples_of(before, log_samples) + log_samples[run.position:run.position + HEAD])
    if position < 0:
        return None
    return Run(before.start, run.end, position, before.count + run.count)


def _split(runs: list[Run], log_samples: bytes) -> list[Run]:
    """Split runs that hold more than one hit."""
    heads = {log_samples[run.position:run.position + HEAD] for run in runs}
    heads = {head for head in heads if max(head) - min(head) >= SILENT_HEAD}
    hits = []
    for run in runs:
        steps = (run.end - run.start) / (run.count - 1)  # per sample
        starts = _hit_starts(_samples_of(run, log_samples), heads)
        for first, after in pairwise([*starts, run.count]):
            hits.append(Run(start=run.start + round(first * steps), end=run.start + round((after - 1) * steps),
                            position=run.position + first, count=after - first))
    return hits


def _hit_starts(samples: bytes, heads: set[bytes]) -> list[int]:
    """Where a drum starts in a run's samples."""
    starts = [0]
    for position in range(HEAD, len(samples)):
        if position - starts[-1] >= HEAD and samples[position:position + HEAD] in heads:
            starts.append(position)
    return starts


def _different_drums(runs: list[Run], log_samples: bytes) -> tuple[list[bytes], dict[tuple[int, int], int]]:
    """The samples of every drum, and the number of the drum at each position and count.

    Logs often hold several copies of a drum: cut short, starting late, or with samples missing.
    Those count as the same drum.
    """
    drums: list[bytes] = []
    drum_at: dict[tuple[int, int], int] = {}
    longest_first = sorted({(run.position, run.count) for run in runs}, key=lambda place: (-place[1], place[0]))
    for position, count in longest_first:
        samples = log_samples[position:position + count]
        drum = next((number for number, known in enumerate(drums) if _is_copy(samples, known)), len(drums))
        if drum == len(drums):
            drums.append(samples)
        drum_at[position, count] = drum
    return drums, drum_at


def _is_copy(samples: bytes, known: bytes) -> bool:
    """Whether nearly all of a drum is at about the same place in a known one, going by every other piece."""
    starts = range(0, max(len(samples) - 2 * PIECE, 1), 2 * PIECE)
    found = 0
    for start in starts:
        piece = samples[start:start + PIECE]
        if known.find(piece, max(start - UNHEARD_SAMPLES, 0), start + PIECE + UNHEARD_SAMPLES) >= 0:
            found += 1
    return found > 0.9 * len(starts)


def _samples_of(run: Run, log_samples: bytes) -> bytes:
    return log_samples[run.position:run.position + run.count]


def _rate(runs: tuple[Run, ...]) -> float:
    """The playback speed that all drums share, in Hz."""
    rates = [((run.count - 1) * RATE / (run.end - run.start), run.start) for run in runs if run.count > HEAD]
    if not rates:
        return 0.0
    median, _ = sorted(rates)[len(rates) // 2]
    for rate, start in rates:
        if abs(rate / median - 1) > SPEED_SLACK:
            raise ValueError(f"the drum at {start / RATE:.2f} s plays at {rate:.0f} Hz, the others at {median:.0f}: "
                             "they all need the same speed")
    return median
