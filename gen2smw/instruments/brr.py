"""Encode samples as BRR, the SNES format, with AddmusicK's two-byte loop header."""

from __future__ import annotations

import math
from itertools import product
from typing import NamedTuple

import numpy as np

BLOCK = 16  # samples per block
BLOCK_BYTES = 9
HEADER = 2  # bytes
MEMORY = 0xCA00  # bytes that AddmusicK's driver leaves of the sound chip's 64 KB, from its report on the shortest songs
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
    samples = np.rint(wave).astype(int).tolist()
    blocks = _best_blocks(samples[:loop])
    if loop is not None:
        # A loop at key-on still needs filter 0 to discard the voice's old decoder history.
        blocks.extend(_best_loop(samples[loop:], blocks[-1]) if blocks else _best_blocks(samples[loop:]))
    encoded = bytearray(loop_bytes.to_bytes(HEADER, "little"))
    for block in blocks:
        encoded.append(block.shift << 4 | block.filter << 2 | (loop is not None) << 1 | (block is blocks[-1]))
        for high, low in zip(block.steps[::2], block.steps[1::2]):
            encoded.append((high & 15) << 4 | low & 15)
    return bytes(encoded)


def _best_loop(wave: list[int], before: _Block) -> list[_Block]:
    """Search from actual loop-end states; keep the least worst error over all turns."""
    best = _best_blocks(wave)  # Filter 0 remains a stable fallback.
    least = sum(block.error for block in best)
    state = best[-1].last, best[-1].before_last
    seen = set()
    while state not in seen:
        seen.add(state)
        blocks = _best_blocks(wave, state)
        error, state = _repeated(blocks, wave, (before.last, before.before_last))
        if error < least:
            best, least = blocks, error
    return best


def _repeated(blocks: list[_Block], wave: list[int], state: tuple[int, int]) -> tuple[float, tuple[int, int]]:
    """Decode until the finite hardware state repeats. Reject cycles longer than one turn."""
    seen, worst = set(), 0
    while state not in seen:
        seen.add(state)
        last, before_last = state
        wanted, error = iter(wave), 0
        for block in blocks:
            times, less, down, times_before, more = FILTERS[block.filter]
            size = 1 << block.shift >> 1
            for step in block.steps:
                guess = times * last + (-less * last >> down) - times_before * before_last + (more * before_last >> 4)
                before_last, last = last, _clamp(guess + step * size)
                error += (last - next(wanted)) ** 2
        worst = max(worst, error)
        following = last, before_last
        if following == state:
            return worst, following
        state = following
    return math.inf, state


def _clamp(sample: int) -> int:
    # S-DSP: clamp to signed 16 bits, then wrap to signed 15 bits (before output doubling).
    # Hardware implementation: https://github.com/snes9xgit/snes9x/blob/master/apu/bapu/dsp/SPC_DSP.cpp (decode_brr).
    return (max(-32768, min(32767, sample)) + 16384) % 32768 - 16384


def _best_blocks(wave: list[int], state: tuple[int, int] | None = None) -> list[_Block]:
    """Choose each BRR block by its squared decoding error."""
    blocks = []
    options = [*product(range(len(FILTERS)), SHIFTS)]
    last, before_last = state or (0, 0)
    for start in range(0, len(wave), BLOCK):
        samples, best = wave[start:start + BLOCK], None
        # The first block has nothing before it, which only filter 0 doesn't need
        choices = [blocks[-1][1:3], *options] if blocks else options if state is not None else options[:len(SHIFTS)]
        for number, shift in choices:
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
        before_last, last = last, _clamp(guess + step * size)
        error += (last - wanted) ** 2
        if error > most:
            return None
        steps.append(step)
    return _Block(error, number, shift, steps, last, before_last)
