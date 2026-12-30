"""Play the streams of a VGM file: it only says which samples to send to a chip and how fast, and the player does it."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import IntEnum

SAME_START = 0xFFFFFFFF  # stands for the place where the stream started the last time
BACKWARDS, REPEATS = 0x10, 0x80  # bits that go with a length


class LengthIn(IntEnum):
    """What the length of a stream is counted in."""

    LAST = 0  # nothing: it's as long as the last time
    SAMPLES = 1
    MILLISECONDS = 2
    REST = 3  # nothing: it goes on until there are no more samples
    BYTES = 15


@dataclass
class Bank:
    """The samples of one kind that a file stores, in one row."""

    samples: bytearray = field(default_factory=bytearray)
    blocks: list[range] = field(default_factory=list)  # where each piece that the file has is in there

    def add(self, samples: bytes) -> None:
        self.blocks.append(range(len(self.samples), len(self.samples) + len(samples)))
        self.samples += samples


class Stream:
    """Sends the samples of a bank to a chip, evenly. `rate` is how many steps a second has."""

    def __init__(self, rate: int) -> None:
        self.chip: int | None = None  # as in the file's header
        self.port = self.register = 0
        self.bank = 0  # its kind
        self.size = 1  # of a sample, in bytes
        self._rate = rate
        self._every, self._offset = 1, 0  # plays only some of the samples: every other one if two streams share a bank
        self._hz = 0
        self._start = self._count = 0
        self._places = range(0)  # in the bank, that it plays
        self._played = 0  # how many so far
        self._even_since = 0.0, 0  # when it got its speed, and how many it had played by then
        self._repeats = False

    @property
    def is_playing(self) -> bool:
        return self._hz > 0 and len(self._places) > (0 if self._repeats else self._played)

    @property
    def turn(self) -> int | None:
        """How many samples it plays before it starts again, if it does."""
        return len(self._places) if self._repeats else None

    def set_bank(self, kind: int, every: int, offset: int) -> None:
        self.bank, self._every, self._offset = kind, max(every, 1), offset

    def set_speed(self, time: int, hz: int) -> None:
        """How many samples it plays each second. This can change while it plays."""
        if self.is_playing and hz:
            self._even_since = time + max(self._next - time, 0) * self._hz / hz, self._played
        self._hz = hz

    def start(self, time: int, start: int, length: int, mode: int, bank: Bank) -> None:
        """Play from some place in the bank on. `mode` is a LengthIn, with the bits for BACKWARDS and REPEATS."""
        apart = self._every * self.size
        if start != SAME_START:
            self._start = start + self._offset * self.size
        match mode & 15:
            case LengthIn.SAMPLES:
                self._count = length
            case LengthIn.MILLISECONDS:
                self._count = length * self._hz // 1000
            case LengthIn.REST:
                self._count = max(math.ceil((len(bank.samples) - self._start) / apart), 0)
            case LengthIn.BYTES:
                self._count = length // apart
        places = range(self._start, self._start + self._count * apart, apart)
        self._places = places[::-1] if mode & BACKWARDS else places
        self._repeats = bool(mode & REPEATS)
        self._played, self._even_since = 0, (time, 0)

    def stop(self) -> None:
        self._places = range(0)

    def play_until(self, time: int) -> Iterator[tuple[int, int]]:
        """When it plays each sample before some time, and the place of that in the bank."""
        while self.is_playing and (now := math.ceil(self._next)) < time:
            yield now, self._places[self._played % len(self._places)]
            self._played += 1

    @property
    def _next(self) -> float:
        """When it plays the next sample."""
        since, played = self._even_since
        return since + (self._played - played) * self._rate / self._hz
