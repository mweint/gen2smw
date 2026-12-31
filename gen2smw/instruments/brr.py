"""Encode samples as BRR, the SNES format, with AddmusicK's two-byte loop header."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np

BLOCK = 16  # samples per block
BLOCK_BYTES = 9
HEADER = 2  # bytes
LAST_SAMPLES = 64  # to remember
PEAK = 14500  # the SNES distorts samples much louder than this
# What the decoder's filters guess the next sample to be, with their rounding: so many times the last one, less some
# of that (as a multiple, and how far that is shifted down), less the one before it, plus some of that (in 16ths)
FILTERS = (0, 0, 0, 0, 0), (1, 1, 4, 0, 0), (2, 3, 5, 1, 1), (2, 13, 6, 1, 3)
SHIFTS = range(1, 13)
LOOP_TRIES = 9  # times to encode a loop; 17 got 1 more of 89 loops within 3 dB of one that plays once (measured)
LOOP_PASSES = 16  # times to play a loop: the decoder forgets what it came from by 4.5 dB a block or more, if at all


class _Block(NamedTuple):
    """The best one is the smallest."""

    error: int  # squared
    filter: int
    shift: int
    steps: list[int]  # what each sample adds to the filter's guess, before the shift
    last: int  # the last two decoded samples
    before_last: int


class Brr:
    """A sample in this format. Its size is known at once, and only `bytes` encodes it, because that takes long."""

    def __init__(self, wave: np.ndarray, loop: int | None = None) -> None:
        """`loop` is where it loops back to, on a block edge.

        The samples before `loop` should match the end, because the decoder carries over the last two.
        """
        if len(wave) % BLOCK or (loop or 0) % BLOCK:
            raise ValueError(f"{len(wave)} samples looping at {loop}: both must be multiples of {BLOCK}")
        if (peak := np.abs(wave).max()) > PEAK:
            raise ValueError(f"the wave peaks at {peak:.0f}, over {PEAK}")
        self._sound = tuple(np.round(wave).astype(int).tolist()), loop

    def __len__(self) -> int:
        return HEADER + len(self._sound[0]) // BLOCK * BLOCK_BYTES

    def __bytes__(self) -> bytes:
        return _encoded(*self._sound)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Brr) and len(self) == len(other) and (
            self._sound == other._sound or bytes(self) == bytes(other))

    def __hash__(self) -> int:
        return hash(len(self))


@lru_cache(LAST_SAMPLES)
def _encoded(wave: tuple[int, ...], loop: int | None) -> bytes:
    loop_bytes = (loop or 0) // BLOCK * BLOCK_BYTES
    blocks = _best_blocks(wave)
    if loop:  # one from the start begins with filter 0, which plays the same after anything
        blocks[loop // BLOCK:] = _best_loop(wave[loop:], blocks[loop // BLOCK:], blocks[loop // BLOCK - 1])
    encoded = bytearray(loop_bytes.to_bytes(HEADER, "little"))
    for block in blocks:
        encoded.append(block.shift << 4 | block.filter << 2 | (loop is not None) << 1 | (block is blocks[-1]))
        for high, low in zip(block.steps[::2], block.steps[1::2]):
            encoded.append((high & 15) << 4 | low & 15)
    return bytes(encoded)


def _best_loop(wave: tuple[int, ...], blocks: list[_Block], before: _Block) -> list[_Block]:
    """Encode a loop so that it's close to the wave every time it plays, and not only the first.

    From the second time on, the decoder comes to its start from its own end and not from the block `before` it. What
    it guesses from that can be far off, for as long as the note is held. So the loop is encoded again after what the
    decoder holds by then, which changes what it holds, a few times. The one that it plays best is kept. That can be
    the one that begins with filter 0, which is coarse but plays the same after anything.
    """
    best = _best_blocks(wave)
    least, *_ = _repeated(best, before, wave)
    for _ in range(LOOP_TRIES):
        error, last, before_last = _repeated(blocks, before, wave)
        if error < least:
            best, least = blocks, error
        blocks = _best_blocks(wave, blocks[-1]._replace(last=last, before_last=before_last))
    return best


def _repeated(blocks: list[_Block], before: _Block, wave: tuple[int, ...]) -> tuple[int, int, int]:
    """How far the decoder is from the wave when it plays a loop over and over (squared), and its last two samples.

    It comes from the block `before` the loop. A sample that is too loud for it wraps around.
    """
    error, last, before_last = 0, before.last, before.before_last
    for _ in range(LOOP_PASSES):
        wanted = iter(wave)
        for block in blocks:
            times, less, down, times_before, more = FILTERS[block.filter]
            for step in block.steps:
                guess = times * last + (-less * last >> down) - times_before * before_last + (more * before_last >> 4)
                sample = max(min(guess + step * (1 << block.shift >> 1), 32767), -32768)
                before_last, last = last, (sample + 16384) % 32768 - 16384
                error += (last - next(wanted)) ** 2
    return error, last, before_last


def _best_blocks(wave: tuple[int, ...], after: _Block | None = None) -> list[_Block]:
    """Try every filter and shift for each block and keep the best. `after` is the block that the decoder comes from.

    What was best for the block before often is again. So it comes first, and most others soon turn out to be worse.
    """
    blocks: list[_Block] = [after] if after else []
    options = [*product(range(len(FILTERS)), SHIFTS)]
    last, before_last = (after.last, after.before_last) if after else (0, 0)
    for start in range(0, len(wave), BLOCK):
        samples, best = wave[start:start + BLOCK], None
        # The first block has nothing before it, which only filter 0 doesn't need
        for number, shift in [blocks[-1][1:3], *options] if blocks else options[:len(SHIFTS)]:
            block = _encoded_block(samples, number, shift, last, before_last, best.error if best else math.inf)
            if block and (best is None or block < best):
                best = block
        last, before_last = best.last, best.before_last
        blocks.append(best)
    return blocks[1:] if after else blocks


def _encoded_block(samples: tuple[int, ...], number: int, shift: int, last: int, before_last: int,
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
