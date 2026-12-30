"""Encode samples as BRR, the SNES format, with AddmusicK's two-byte loop header."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLOCK = 16  # samples per block
BLOCK_BYTES = 9
PEAK = 14500  # the SNES distorts samples much louder than this
FILTERS = 4
SHIFTS = np.arange(1, 13)


@dataclass(frozen=True)
class _Block:
    filter: int
    shift: int
    steps: list[int]  # what each sample adds to the filter's guess, before the shift


def encode(wave: np.ndarray, loop: int | None = None) -> bytes:
    """Encode a sample. `loop` is where it loops back to, on a block edge.

    The samples before `loop` should match the end, because the decoder carries over the last two.
    """
    if len(wave) % BLOCK or (loop or 0) % BLOCK:
        raise ValueError(f"{len(wave)} samples looping at {loop}: both must be multiples of {BLOCK}")
    if (peak := np.abs(wave).max()) > PEAK:
        raise ValueError(f"the wave peaks at {peak:.0f}, over {PEAK}")
    loop_bytes = (loop or 0) // BLOCK * BLOCK_BYTES
    blocks = _best_blocks(np.round(wave))
    encoded = bytearray(loop_bytes.to_bytes(2, "little"))
    for block in blocks:
        encoded.append(block.shift << 4 | block.filter << 2 | (loop is not None) << 1 | (block is blocks[-1]))
        for high, low in zip(block.steps[::2], block.steps[1::2]):
            encoded.append((high & 15) << 4 | low & 15)
    return bytes(encoded)


def _best_blocks(wave: np.ndarray) -> list[_Block]:
    """Try every filter and shift for each block and keep the best."""
    blocks = []
    last = before_last = 0
    for block in wave.reshape(-1, BLOCK):
        steps, lasts, before_lasts, errors = _try_all(block, last, before_last)
        if not blocks:
            errors[1:] = np.inf  # the first block has nothing before it, which only filter 0 doesn't need
        best = np.unravel_index(errors.argmin(), errors.shape)
        last, before_last = lasts[best], before_lasts[best]
        blocks.append(_Block(int(best[0]), int(SHIFTS[best[1]]), steps[:, *best].tolist()))
    return blocks


def _try_all(block: np.ndarray, last: int, before_last: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a block with every filter (rows) and shift (columns), after the two samples before it.

    Returns the steps, the last two decoded samples, and the squared error of each.
    """
    shape = FILTERS, len(SHIFTS)
    lasts, before_lasts = np.full(shape, last), np.full(shape, before_last)
    steps = np.zeros((BLOCK, *shape), np.int64)
    errors = np.zeros(shape)
    for i, wanted in enumerate(block):
        guess = _predict(lasts, before_lasts)
        steps[i] = np.clip(np.round((wanted - guess) * 2 / (1 << SHIFTS)), -8, 7)
        decoded = np.clip(guess + ((steps[i] << SHIFTS) >> 1), -16384, 16383)
        errors += (decoded - wanted) ** 2
        lasts, before_lasts = decoded, lasts
    return steps, lasts, before_lasts, errors


def _predict(last: np.ndarray, before_last: np.ndarray) -> np.ndarray:
    """The decoder's four filters, one per row, with its rounding."""
    guess = np.zeros_like(last)
    guess[1] = last[1] + (-last[1] >> 4)
    guess[2] = (last[2] << 1) + (-((last[2] << 1) + last[2]) >> 5) - before_last[2] + (before_last[2] >> 4)
    guess[3] = ((last[3] << 1) + (-(last[3] + (last[3] << 2) + (last[3] << 3)) >> 6)
                - before_last[3] + (((before_last[3] << 1) + before_last[3]) >> 4))
    return guess
