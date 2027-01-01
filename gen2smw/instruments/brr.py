"""Encode samples as BRR, the SNES format, with AddmusicK's two-byte loop header."""

from __future__ import annotations

import math
from itertools import product
from typing import NamedTuple

import numpy as np

BLOCK = 16  # samples per block
BLOCK_BYTES = 9
HEADER = 2  # bytes
PEAK = 14500  # the SNES distorts samples much louder than this
# What the decoder's filters guess the next sample to be, with their rounding: so many times the last one, less some
# of that (as a multiple, and how far that is shifted down), less the one before it, plus some of that (in 16ths)
FILTERS = (0, 0, 0, 0, 0), (1, 1, 4, 0, 0), (2, 3, 5, 1, 1), (2, 13, 6, 1, 3)
SHIFTS = range(1, 13)


class _Block(NamedTuple):
    """The best one is the smallest."""

    error: int  # squared
    filter: int
    shift: int
    steps: list[int]  # what each sample adds to the filter's guess, before the shift
    last: int  # the last two decoded samples
    before_last: int


def encode(wave: np.ndarray, loop: int | None) -> bytes:
    loop_bytes = (loop or 0) // BLOCK * BLOCK_BYTES
    # Start the loop with filter zero so its decoding never depends on the preceding turn.
    samples = np.rint(wave).astype(int).tolist()
    blocks = _best_blocks(samples[:loop])
    if loop is not None:
        blocks.extend(_best_blocks(samples[loop:]))
    encoded = bytearray(loop_bytes.to_bytes(HEADER, "little"))
    for block in blocks:
        encoded.append(block.shift << 4 | block.filter << 2 | (loop is not None) << 1 | (block is blocks[-1]))
        for high, low in zip(block.steps[::2], block.steps[1::2]):
            encoded.append((high & 15) << 4 | low & 15)
    return bytes(encoded)


def _best_blocks(wave: list[int]) -> list[_Block]:
    """Choose each BRR block by its squared decoding error."""
    blocks = []
    options = [*product(range(len(FILTERS)), SHIFTS)]
    last, before_last = 0, 0
    for start in range(0, len(wave), BLOCK):
        samples, best = wave[start:start + BLOCK], None
        # The first block has nothing before it, which only filter 0 doesn't need
        for number, shift in [blocks[-1][1:3], *options] if blocks else options[:len(SHIFTS)]:
            block = _encoded_block(samples, number, shift, last, before_last, best.error if best else math.inf)
            if block and (best is None or block < best):
                best = block
        last, before_last = best.last, best.before_last
        blocks.append(best)
    return blocks


def _encoded_block(samples: list[int], number: int, shift: int, last: int, before_last: int,
                   most: float) -> _Block | None:
    """Encode a block with one filter and shift, after the two samples before it. None if its error is over `most`."""
    times, less, down, times_before, more = FILTERS[number]
    size = 1 << shift >> 1
    error, steps = 0, []
    for wanted in samples:
        guess = times * last + (-less * last >> down) - times_before * before_last + (more * before_last >> 4)
        step = round((wanted - guess) / size)
        if step > 7:
            step = 7
        elif step < -8:
            step = -8
        before_last, last = last, guess + step * size
        if last > 16383:
            last = 16383
        elif last < -16384:
            last = -16384
        error += (last - wanted) ** 2
        if error > most:
            return None
        steps.append(step)
    return _Block(error, number, shift, steps, last, before_last)
