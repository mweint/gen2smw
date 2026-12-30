"""Encode samples as BRR, the SNES format, with AddmusicK's two-byte loop header."""

from __future__ import annotations

import numpy as np

BLOCK = 16  # samples per 9-byte block
PEAK = 14500  # the SNES distorts samples much louder than this


def encode(wave: np.ndarray, loop: int | None = None) -> bytes:
    """Encode a sample. `loop` is where it loops back to, on a block edge.

    The samples before `loop` should match the end, because the decoder carries over the last two.
    """
    if len(wave) % BLOCK or (loop or 0) % BLOCK:
        raise ValueError(f"{len(wave)} samples looping at {loop}: both must be multiples of {BLOCK}")
    if (peak := np.abs(wave).max()) > PEAK:
        raise ValueError(f"the wave peaks at {peak:.0f}, over {PEAK}")
    out = bytearray(((loop or 0) // BLOCK * 9).to_bytes(2, "little"))
    rows = _encode(np.round(wave)).tolist()
    for i, (kind, shift, *steps) in enumerate(rows):
        out.append(shift << 4 | kind << 2 | (loop is not None) << 1 | (i == len(rows) - 1))
        out += bytes((steps[j] & 15) << 4 | steps[j + 1] & 15 for j in range(0, BLOCK, 2))
    return bytes(out)


def _predict(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The decoder's four filters, one per row. `a` is the last sample, `b` the one before."""
    out = np.zeros_like(a)
    out[1] = a[1] + (-a[1] >> 4)
    out[2] = (a[2] << 1) + (-((a[2] << 1) + a[2]) >> 5) - b[2] + (b[2] >> 4)
    out[3] = (a[3] << 1) + (-(a[3] + (a[3] << 2) + (a[3] << 3)) >> 6) - b[3] + (((b[3] << 1) + b[3]) >> 4)
    return out


def _encode(x: np.ndarray) -> np.ndarray:
    """Try every filter and shift for each block and keep the best."""
    rows, a, b = np.zeros((len(x) // BLOCK, 18), np.int64), 0, 0
    shifts = np.arange(1, 13)
    steps = np.zeros((BLOCK, 4, len(shifts)), np.int64)
    for i, block in enumerate(x.reshape(-1, BLOCK)):
        p, q = np.full(steps.shape[1:], a), np.full(steps.shape[1:], b)
        error = np.zeros(p.shape)
        if i == 0:
            error[1:] = np.inf
        for j, want in enumerate(block):
            base = _predict(p, q)
            steps[j] = np.clip(np.round((want - base) * 2 / (1 << shifts)), -8, 7)
            p, q = np.clip(base + ((steps[j] << shifts) >> 1), -16384, 16383), p
            error += (p - want) ** 2
        best = np.unravel_index(error.argmin(), error.shape)
        a, b = p[best], q[best]
        rows[i] = best[0], shifts[best[1]], *steps[:, *best]
    return rows
