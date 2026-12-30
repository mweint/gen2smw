"""Unpack the samples that a VGM file stores with fewer bits than they have.

They're one row of bits. Each few of them stand for a sample, or for how far it is from the one before (DPCM). The file
can have tables that say what they stand for.
"""

from __future__ import annotations

import struct
from enum import IntEnum
from typing import NamedTuple

import numpy as np


class _Packing(IntEnum):
    BITS = 0
    DPCM = 1


class _Meaning(IntEnum):
    """What the bits of _Packing.BITS are."""

    LOW_BITS = 0
    HIGH_BITS = 1
    PLACE_IN_TABLE = 2


class _Table(NamedTuple):
    bits: tuple[int, int]  # of a sample, and of a packed one
    values: np.ndarray


class Tables:
    """The tables that a file has had so far."""

    def __init__(self) -> None:
        self._tables: dict[tuple[int, int], _Table] = {}  # by packing and meaning; a new one replaces the last

    def add(self, block: bytes) -> None:
        """Read a table."""
        packing, meaning, bits, packed_bits, count = struct.unpack_from("<BBBBH", block)
        number = _number(bits)
        values = np.frombuffer(block[6:6 + count * number.itemsize], number)
        self._tables[packing, meaning] = _Table((bits, packed_bits), values.astype(int))

    def unpack(self, block: bytes) -> bytes:
        """The samples of a packed block. Those with more than 8 bits take two bytes."""
        packing, size, bits, packed_bits, meaning, base = struct.unpack_from("<BIBBBH", block)
        if packing not in (*_Packing,) or not packed_bits:
            raise ValueError("the drum samples are packed in an unknown way")
        number = _number(bits)
        values = _read_bits(np.frombuffer(block, np.uint8, offset=10), packed_bits, size // number.itemsize)
        if packing == _Packing.DPCM:
            samples = base + np.cumsum(self._look_up(values, (packing, 0), (bits, packed_bits)))
        elif meaning == _Meaning.PLACE_IN_TABLE:
            samples = self._look_up(values, (packing, meaning), (bits, packed_bits))
        else:
            samples = base + (values << bits - packed_bits if meaning == _Meaning.HIGH_BITS else values)
        return (samples & (1 << bits) - 1).astype(number).tobytes()

    def _look_up(self, values: np.ndarray, kind: tuple[int, int], bits: tuple[int, int]) -> np.ndarray:
        table = self._tables.get(kind)
        if not table or table.bits != bits or values.max(initial=0) >= len(table.values):
            raise ValueError("the drum samples are packed, and the file lacks the table to unpack them")
        return table.values[values]


def _number(bits: int) -> np.dtype:
    """How a file stores numbers of so many bits."""
    return np.dtype(np.uint8 if bits <= 8 else "<u2")


def _read_bits(packed: np.ndarray, size: int, count: int) -> np.ndarray:
    """Read up to `count` numbers of so many bits, highest first. If they're more than 8, the low 8 come first."""
    count = min(count, 8 * len(packed) // size)
    bits = np.unpackbits(packed)[:count * size].reshape(count, size)
    values = np.zeros(count, int)
    for low in range(0, size, 8):
        part = bits[:, low:low + 8]
        values |= part @ (1 << np.arange(part.shape[1])[::-1]) << low
    return values
