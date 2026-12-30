"""Fit volume slides to a held sound that gets louder and softer in a way that the S-DSP's envelope can't."""

from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import numpy as np

from gen2smw.instruments.volume import STEP

LONGEST = 1.59  # seconds; AddmusicK counts up to 255 ticks for a slide or until it starts, and the fastest take 1/160 s
SHORTEST = 0.1
MOMENTS = 16  # how many times to try for each start and end
FAINTEST = 0.01  # share
FLOOR = 30  # dB below the peak; it doesn't matter what is quieter


class Slide(NamedTuple):
    start: float  # seconds from the start of the note
    seconds: float  # 0 if it's there at once, which is how each note starts
    share: float  # of the instrument's v, where it goes to


def fit(wanted: np.ndarray, own: np.ndarray, count: int) -> tuple[Slide, ...]:
    """The one or two slides that bring one volume closest to another one, after where it has to start.

    Both volumes are as in `levels`. If they're too short for slides, there are none.
    """
    floor = max(wanted.max(), own.max()) - FLOOR
    wanted, own = np.maximum(wanted, floor), np.maximum(own, floor)
    shares = 10 ** ((wanted - own) / 40)  # AddmusicK squares v
    moments = np.linspace(0, len(wanted) * STEP, MOMENTS + 1)
    options = [[(0.0, end)] for end in moments]
    if count > 1:
        options += [[(0.0, end), later] for end in moments for later in combinations(moments, 2) if later[0] >= end]
    options = [spans for spans in options
               if all(start <= LONGEST and SHORTEST <= end - start <= LONGEST for start, end in spans)]
    if not options:
        return ()
    spans, found = min(((spans, *_fit_at(spans, shares)) for spans in options), key=lambda fit: fit[2])[:2]
    return tuple(Slide(start, end - start, float(share)) for (start, end), share in zip([(0.0, 0.0), *spans], found))


def _fit_at(spans: list[tuple[float, float]], shares: np.ndarray) -> tuple[np.ndarray, float]:
    """The best shares at the start and after slides at these times, and how far off those are."""
    seconds = np.arange(len(shares)) * STEP
    done = np.array([seconds >= 0, *(np.interp(seconds, span, (0, 1)) for span in spans), seconds < 0], dtype=float)
    each = (done[:-1] - done[1:]).T  # how much of the volume each share makes up
    found = np.linalg.lstsq(each / shares[:, None], np.ones(len(shares)), rcond=None)[0].clip(FAINTEST)
    return found, float((np.log(each @ found / shares) ** 2).mean())


def volume(slides: tuple[Slide, ...], seconds: np.ndarray) -> np.ndarray:
    """What slides from `fit` multiply a sound with at some times."""
    first, *later = slides
    times, shares = [0.0], [first.share]
    for slide in later:
        times += [slide.start, slide.start + slide.seconds]
        shares += [shares[-1], slide.share]
    return np.interp(seconds, times, shares) ** 2
