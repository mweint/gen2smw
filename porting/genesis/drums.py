"""Find the drum hits and their samples."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from porting.genesis.vgm import RATE, UNHEARD, Log, Run

HEAD = 64  # samples used to recognise the start of a drum
PLAIN = 12  # a head that moves less than this is silence
EVEN = 0.05  # allowed difference in playback speed between hits
LATE = UNHEARD // 5  # UNHEARD in drum samples, at five steps each
PIECE = 16  # samples per piece when comparing two drums


@dataclass(frozen=True)
class Hit:
    start: int
    end: int  # when the sample ends or the next hit cuts it off
    drum: int  # index into Drums.sounds


@dataclass(frozen=True)
class Drums:
    hits: tuple[Hit, ...]
    sounds: tuple[bytes, ...]  # unsigned 8-bit samples
    rate: float  # Hz


def read(log: Log) -> Drums:
    """Find every hit and the drum it plays.

    Logs often hold several copies of a drum: cut short, starting late, or with samples missing.
    Those count as the same drum.
    """
    runs = _split(_mended(log), log.samples)
    sounds: list[bytes] = []
    which: dict[tuple[int, int], int] = {}
    for position, count in sorted({(r.position, r.count) for r in runs}, key=lambda s: (-s[1], s[0])):
        sound = log.samples[position:position + count]
        drum = next((i for i, known in enumerate(sounds) if _same(sound, known)), len(sounds))
        if drum == len(sounds):
            sounds.append(sound)
        which[position, count] = drum
    hits = tuple(Hit(r.start, r.end, which[r.position, r.count]) for r in runs)
    return Drums(hits, tuple(sounds), _rate(log.runs))


def _mended(log: Log) -> list[Run]:
    """Join hits that the log splits in two."""
    longest: Counter[int] = Counter()
    for run in log.runs:
        longest[run.position] = max(longest[run.position], run.count)
    out: list[Run] = []
    for run in log.runs:
        if run.count < LATE:
            continue
        before = out[-1] if out else None
        if before and run.start - before.end <= UNHEARD and before.count < longest[before.position]:
            joined = (log.samples[before.position:before.position + before.count]
                      + log.samples[run.position:run.position + HEAD])
            if (position := log.samples.find(joined)) >= 0:
                out[-1] = Run(before.start, run.end, position, before.count + run.count)
                continue
        out.append(run)
    return out


def _split(runs: list[Run], samples: bytes) -> list[Run]:
    """Split runs that hold more than one hit."""
    heads = {samples[r.position:r.position + HEAD] for r in runs}
    heads = {head for head in heads if max(head) - min(head) >= PLAIN}
    out = []
    for run in runs:
        sound = samples[run.position:run.position + run.count]
        starts = [0]
        for at in range(HEAD, run.count):
            if at - starts[-1] >= HEAD and sound[at:at + HEAD] in heads:
                starts.append(at)
        step = (run.end - run.start) / (run.count - 1)
        for start, end in zip(starts, [*starts[1:], run.count]):
            out.append(Run(run.start + round(start * step), run.start + round((end - 1) * step),
                           run.position + start, end - start))
    return out


def _same(sound: bytes, known: bytes) -> bool:
    """Whether one drum is a copy of another, possibly cut short or with samples missing."""
    places = range(0, max(len(sound) - 2 * PIECE, 1), 2 * PIECE)
    found = sum(known.find(sound[at:at + PIECE], max(at - LATE, 0), at + LATE + PIECE) >= 0 for at in places)
    return found > 0.9 * len(places)


def _rate(runs: tuple[Run, ...]) -> float:
    rates = [((r.count - 1) * RATE / (r.end - r.start), r.start) for r in runs if r.count > HEAD]
    middle = sorted(rates)[len(rates) // 2][0] if rates else 0.0
    for rate, start in rates:
        if abs(rate / middle - 1) > EVEN:
            raise ValueError(f"the drum at {start / RATE:.2f} s plays at {rate:.0f} Hz, the others at {middle:.0f}: "
                             "they all need the same speed")
    return middle
