"""Read and write VGM files: logs of everything a Genesis game sends to its sound chips."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

from gen2smw.reading import ym2612

RATE = 44100  # VGM time steps per second
FRAME = 735  # 1/60 s; the game only updates the music once per frame
PAL_FRAME = 882  # 1/50 s
UNHEARD = 220  # 5 ms: anything replaced or paused this briefly can't be heard

SAMPLE = 2  # stands in for the port number of a drum sample; the chip's own are 0 and 1
SQUARE_CLOCK = 3579545  # Hz, NTSC consoles
HEADER_SIZE = 0x40


class Command(NamedTuple):
    """A write to one of the FM chip's registers, or a drum sample."""

    time: int
    port: int
    register: int
    value: int


@dataclass
class Run:
    """Drum samples played back to back."""

    start: int
    end: int
    position: int  # index into Log.samples
    count: int


@dataclass(frozen=True)
class Tags:
    title: str = ""
    game: str = ""
    author: str = ""


@dataclass(frozen=True)
class Log:
    """A VGM file. Times are in steps of 1/RATE seconds."""

    commands: tuple[Command, ...]
    length: int
    loop: int | None = None  # where the end jumps back to
    runs: tuple[Run, ...] = ()
    samples: bytes = b""
    tags: Tags = Tags()


class _Header(IntEnum):
    """Where the header's fields are. Offsets are counted from their own field."""

    END_OFFSET = 0x04
    VERSION = 0x08
    SQUARE_CLOCK = 0x0C
    OLD_FM_CLOCK = 0x10  # before version 1.10, for all FM chips
    TAGS_OFFSET = 0x14
    LENGTH = 0x18
    LOOP_OFFSET = 0x1C
    FM_CLOCK = 0x2C
    COMMANDS_OFFSET = 0x34


class _Code(IntEnum):
    """The first byte of each command."""

    SQUARE = 0x50
    FM_PORT_0 = 0x52
    FM_PORT_1 = 0x53
    WAIT = 0x61
    WAIT_FRAME = 0x62
    WAIT_PAL_FRAME = 0x63
    END = 0x66
    SAMPLES = 0x67
    JUMP_TO_SAMPLE = 0xE0


SHORT_WAITS = range(0x70, 0x80)  # commands that wait 1 to 16 steps
SAMPLES_AND_WAITS = range(0x80, 0x90)  # commands that play a drum sample and then wait 0 to 15 steps


def read(data: bytes) -> Log:
    """Read a .vgm or .vgz file. Raises ValueError for anything we can't port."""
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    if not data.startswith(b"Vgm "):
        raise ValueError("this is not a VGM file")
    _check_clock(data)
    reader = _Reader(data)
    reader.read()
    return Log(tuple(reader.commands), reader.time, reader.loop, tuple(reader.runs), reader.samples, _tags(data))


def write(log: Log) -> bytes:
    """Build a VGM file that plays a log."""
    body, time = bytearray(), 0
    for command_time, port, register, value in log.commands:
        body += _wait(command_time - time)
        time = command_time
        if port == SAMPLE:
            body += bytes((_Code.FM_PORT_0, ym2612.DAC, value))
        else:
            body += bytes((_Code.FM_PORT_0 + port, register, value))
    body += _wait(log.length - time)
    body.append(_Code.END)
    return _header(len(body), log.length) + body


def _header(body_size: int, length: int) -> bytes:
    header = bytearray(HEADER_SIZE)
    header[:4] = b"Vgm "
    fields = {
        _Header.END_OFFSET: HEADER_SIZE + body_size - _Header.END_OFFSET,
        _Header.VERSION: 0x150,
        _Header.SQUARE_CLOCK: SQUARE_CLOCK,
        _Header.LENGTH: length,
        _Header.FM_CLOCK: ym2612.CLOCK,
        _Header.COMMANDS_OFFSET: HEADER_SIZE - _Header.COMMANDS_OFFSET,
    }
    for field, value in fields.items():
        struct.pack_into("<I", header, field, value)
    return bytes(header)


def _wait(steps: int) -> bytes:
    """The commands to wait this long. One can only wait 65535 steps."""
    commands = b""
    while steps > 0:
        commands += struct.pack("<BH", _Code.WAIT, min(steps, 0xFFFF))
        steps -= 0xFFFF
    return commands


def _check_clock(data: bytes) -> None:
    field = _Header.FM_CLOCK if _uint32(data, _Header.VERSION) >= 0x110 else _Header.OLD_FM_CLOCK
    clock = _uint32(data, field)
    if abs(clock / ym2612.CLOCK - 1) > 1e-4:
        raise ValueError(f"the FM chip runs at {clock} Hz, not {ym2612.CLOCK}: only NTSC songs are supported")


def _tags(data: bytes) -> Tags:
    start = _pointer(data, _Header.TAGS_OFFSET)
    if start is None:
        return Tags()
    size = _uint32(data, start + 8)
    fields = data[start + 12:start + 12 + size].decode("utf-16-le").split("\0")
    return Tags(title=fields[0], game=fields[2], author=fields[6])  # the others are Japanese, or the console


def _uint32(data: bytes, position: int) -> int:
    return struct.unpack_from("<I", data, position)[0]


def _pointer(data: bytes, field: int) -> int | None:
    """The position a header field points to, if it's set."""
    offset = _uint32(data, field)
    return field + offset if offset else None


class _Reader:
    """Goes through a file's commands and collects what they do."""

    def __init__(self, data: bytes) -> None:
        self.commands: list[Command] = []
        self.runs: list[Run] = []
        self.samples = b""
        self.time = 0
        self.loop: int | None = None
        self._data = data
        self._position = _pointer(data, _Header.COMMANDS_OFFSET) or HEADER_SIZE
        self._next_sample = 0
        self._jumped = True  # whether the file just jumped to the next sample
        self._drums_on = False
        self._sets_volume = False  # whether the next square-wave data is a volume

    def read(self) -> None:
        loop_position = _pointer(self._data, _Header.LOOP_OFFSET)
        while True:
            if self._position == loop_position:
                self.loop = self.time
            code = self._data[self._position]
            if code == _Code.END:
                return
            self._position += self._execute(code, self._position + 1)

    def _execute(self, code: int, start: int) -> int:
        """Do what a command says and return its size. `start` is where the bytes after its code are."""
        data = self._data
        if code in SAMPLES_AND_WAITS:
            self._play_sample()
            self.time += code - SAMPLES_AND_WAITS.start
            return 1
        if code in SHORT_WAITS:
            self.time += code - SHORT_WAITS.start + 1
            return 1
        match code:
            case _Code.FM_PORT_0 | _Code.FM_PORT_1:
                self._write_fm(code - _Code.FM_PORT_0, data[start], data[start + 1])
                return 3
            case _Code.SQUARE:
                self._write_square(data[start])
                return 2
            case _Code.WAIT:
                self.time += struct.unpack_from("<H", data, start)[0]
                return 3
            case _Code.WAIT_FRAME:
                self.time += FRAME
                return 1
            case _Code.WAIT_PAL_FRAME:
                self.time += PAL_FRAME
                return 1
            case _Code.JUMP_TO_SAMPLE:
                self._next_sample, self._jumped = _uint32(data, start), True
                return 5
            case _Code.SAMPLES:
                size = _uint32(data, start + 2)
                self.samples += data[start + 6:start + 6 + size]
                return 7 + size
        raise ValueError(f"unknown VGM command {code:#x} at {start - 1:#x}")

    def _write_fm(self, port: int, register: int, value: int) -> None:
        self.commands.append(Command(self.time, port, register, value))
        if port == 0 and register == ym2612.DAC_ON:
            self._drums_on = bool(value & 0x80)

    def _write_square(self, value: int) -> None:
        """Make sure the square-wave chip is silent."""
        if value & 0x80:
            self._sets_volume = bool(value & 0x10)
        if self._sets_volume and value & 15 != 15:
            raise ValueError(f"the square-wave chip plays at {self.time / RATE:.2f} s, which isn't supported")

    def _play_sample(self) -> None:
        self.commands.append(Command(self.time, SAMPLE, 0, self.samples[self._next_sample]))
        if self._drums_on:
            # Files only jump if the next drum isn't right behind the last, so a pause starts a new one too.
            if self._jumped or self.time - self.runs[-1].end > UNHEARD:
                self.runs.append(Run(self.time, self.time, self._next_sample, 0))
                self._jumped = False
            run = self.runs[-1]
            run.end = self.time
            run.count = self._next_sample - run.position + 1  # with any bytes muted on the way
        self._next_sample += 1
