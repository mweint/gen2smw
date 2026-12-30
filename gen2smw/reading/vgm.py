"""Read and write VGM files: logs of everything a Genesis game sends to its sound chips."""

from __future__ import annotations

import gzip
import struct
from collections import defaultdict
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import NamedTuple

from gen2smw.reading import sn76489, ym2612
from gen2smw.reading.packed import Tables
from gen2smw.reading.streams import BACKWARDS, REPEATS, Bank, LengthIn, Stream

RATE = 44100  # VGM time steps per second
FRAME = 735  # 1/60 s; the game only updates the music once per frame
PAL_FRAME = 882  # 1/50 s, on a European console
PAL_SPEED = 7600489 / ym2612.CLOCK  # how fast a PAL console's chips run
UNHEARD = 220  # 5 ms: anything replaced or paused this briefly can't be heard

# These stand in for the port number, which is 0 or 1 for the FM chip
SAMPLE = 2  # a drum sample
SQUARE = 3  # the square-wave chip
HEADER_SIZE = 0x40


class Command(NamedTuple):
    """A write to a register of the FM chip or the square-wave chip, or a drum sample."""

    time: int
    port: int
    register: int
    value: int


@dataclass
class Run:
    """Drum samples played back to back."""

    position: int | None  # where the file stores the first one, if it does
    times: list[int]
    samples: bytearray  # unsigned 8-bit
    turn: int | None = None  # after how many samples it starts again by itself, if it does

    @property
    def start(self) -> int:
        return self.times[0]

    @property
    def end(self) -> int:
        return self.times[-1]

    def part(self, first: int, after: int) -> Run:
        """The samples from one to another, played once."""
        position = None if self.position is None else self.position + first
        return Run(position, self.times[first:after], self.samples[first:after])


@dataclass(frozen=True)
class Tags:
    title: str = ""
    game: str = ""
    author: str = ""
    porter: str = ""


@dataclass(frozen=True)
class Log:
    """A VGM file. Times are in steps of 1/RATE seconds."""

    commands: tuple[Command, ...]
    length: int
    loop: int | None = None  # where the end jumps back to
    runs: tuple[Run, ...] = ()
    tags: Tags = Tags()
    speed: float = 1.0  # how fast the chips run, compared with those of an NTSC console

    @property
    def frame(self) -> int:
        """How long one of the game's is."""
        return PAL_FRAME if self.speed == PAL_SPEED else FRAME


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
    SET_UP_STREAM = 0x90
    SET_STREAM_BANK = 0x91
    SET_STREAM_SPEED = 0x92
    START_STREAM = 0x93
    STOP_STREAM = 0x94
    START_STREAM_OF_BLOCK = 0x95
    JUMP_TO_SAMPLE = 0xE0


SHORT_WAITS = range(0x70, 0x80)  # commands that wait 1 to 16 steps
SAMPLES_AND_WAITS = range(0x80, 0x90)  # commands that play a drum sample and then wait 0 to 15 steps
STREAM_SIZES = {_Code.SET_UP_STREAM: 5, _Code.SET_STREAM_BANK: 5, _Code.SET_STREAM_SPEED: 6, _Code.START_STREAM: 11,
                _Code.STOP_STREAM: 2, _Code.START_STREAM_OF_BLOCK: 5}  # in bytes

DRUM_SAMPLES = 0  # the kind of samples that are for the FM chip; the others are for other chips
STORED_SAMPLES = range(0x40)  # what comes after these isn't played by commands
PACKED = 0x40  # what is added to a kind if it's packed
UNPACKING_TABLE = 0x7F
ALL_STREAMS = 0xFF
SQUARE_CHIP, FM_CHIP = 0, 2  # their places in the header, which is how streams name them
SECOND_COPY = 0x80  # the bit for another chip of the same kind

# Commands that a song needs to sound right, but that we can't play. The chips are all that can be next to an FM chip
# with this clock: in a Sega CD, a 32X or an arcade machine.
UNSUPPORTED = {
    **dict.fromkeys((0x30, 0xA2, 0xA3), "a second copy of the Genesis's sound chips"),
    **dict.fromkeys((0x68, 0xB1, 0xC2), "the Sega CD's sound chip"),
    0xB2: "the 32X's sound chip",
    0xB6: "an arcade machine's sound chip",
}
# The same for the chips that streams can play on
UNSUPPORTED_CHIPS = {
    **dict.fromkeys((SQUARE_CHIP | SECOND_COPY, FM_CHIP | SECOND_COPY), UNSUPPORTED[0x30]),
    **dict.fromkeys((0x05, 0x10), UNSUPPORTED[0x68]),
    0x11: UNSUPPORTED[0xB2],
}
# The sizes of all other commands, by their first byte. They're for chips that a Genesis doesn't have. 0x4F is for the
# speakers of a Game Gear.
OTHER_SIZES = {
    **dict.fromkeys((*range(0x31, 0x40), 0x4F), 2),
    **dict.fromkeys((*range(0x40, 0x4F), *range(0x51, 0x60), *range(0xA0, 0xC0)), 3),
    **dict.fromkeys(range(0xC0, 0xE0), 4),
    **dict.fromkeys(range(0xE1, 0x100), 5),
}


def read(data: bytes) -> Log:
    """Read a .vgm or .vgz file. Raises ValueError for anything we can't port."""
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    if not data.startswith(b"Vgm "):
        raise ValueError("this is not a VGM file")
    speed = _speed(data)
    reader = _Reader(data)
    reader.read()
    return _with_key_offs_at_end(
        Log(tuple(reader.commands), reader.length, reader.loop, tuple(reader.runs), _tags(data), speed))


def _with_key_offs_at_end(log: Log) -> Log:
    """Let go of the voices that are still held at the end if the loop starts notes on them.

    A log can be cut just before those key offs. But some games start notes on held voices all the time, to play on
    without a new attack.
    """
    if log.loop is None:
        return log
    held: dict[int, bool] = {}  # by voice
    held_first: dict[int, bool] = {}  # whether the first thing that the loop does with a voice is to start a note
    for time, port, register, value in log.commands:
        if (port, register) != (0, ym2612.KEY):
            continue
        voice, starts_note = value & 7, value >> 4 > 0
        if starts_note and held.get(voice):
            return log
        held[voice] = starts_note
        if time >= log.loop - UNHEARD:
            held_first.setdefault(voice, starts_note)
    before_end = log.length - UNHEARD - 1  # where the notes on the loop point can't be yet
    key_offs = [Command(before_end, 0, ym2612.KEY, voice) for voice in held if held[voice] and held_first.get(voice)]
    return replace(log, commands=tuple(sorted([*log.commands, *key_offs], key=lambda command: command.time)))


def write(log: Log) -> bytes:
    """Build a VGM file that plays a log."""
    body, time = bytearray(), 0
    for command_time, port, register, value in log.commands:
        body += _wait(command_time - time)
        time = command_time
        if port == SAMPLE:
            body += bytes((_Code.FM_PORT_0, ym2612.DAC, value))
        elif port == SQUARE:
            for byte in sn76489.written_bytes(register, value):
                body += bytes((_Code.SQUARE, byte))
        else:
            body += bytes((_Code.FM_PORT_0 + port, register, value))
    body += _wait(log.length - time)
    body.append(_Code.END)
    return _header(len(body), log) + body


def _header(body_size: int, log: Log) -> bytes:
    header = bytearray(HEADER_SIZE)
    header[:4] = b"Vgm "
    fields = {
        _Header.END_OFFSET: HEADER_SIZE + body_size - _Header.END_OFFSET,
        _Header.VERSION: 0x150,
        _Header.SQUARE_CLOCK: round(sn76489.CLOCK * log.speed),
        _Header.LENGTH: log.length,
        _Header.FM_CLOCK: round(ym2612.CLOCK * log.speed),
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


def _speed(data: bytes) -> float:
    """How fast the chips run: as in an NTSC console or in a PAL one."""
    field = _Header.FM_CLOCK if _uint32(data, _Header.VERSION) >= 0x110 else _Header.OLD_FM_CLOCK
    clock = _uint32(data, field)
    for speed in (1.0, PAL_SPEED):
        if abs(clock / ym2612.CLOCK / speed - 1) < 1e-3:
            return speed
    raise ValueError(f"the FM chip runs at {clock} Hz, so it isn't a Genesis's")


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
        self.time = 0
        self.length = 0
        self.loop: int | None = None
        self._data = data
        self._position = _pointer(data, _Header.COMMANDS_OFFSET) or HEADER_SIZE
        self._banks: defaultdict[int, Bank] = defaultdict(Bank)  # by kind
        self._tables = Tables()
        self._streams: defaultdict[int, Stream] = defaultdict(lambda: Stream(RATE))  # by number
        self._next_sample = 0
        self._jumped = True  # whether the file just jumped to the next sample
        self._drums_on = False
        self._square_registers = [0] * sn76489.REGISTERS
        self._square_register = 0  # the one that is being written

    def read(self) -> None:
        loop_position = _pointer(self._data, _Header.LOOP_OFFSET)
        while True:
            if self._position == loop_position:
                self.loop = self.time
            if self._data[self._position] == _Code.END:
                break
            self._run_next()
        self.length = self.time
        if self.loop is not None:
            self._play_out(loop_position)

    def _play_out(self, loop_position: int) -> None:
        """Let a streamed drum that still plays at the end go on while the loop starts again."""
        commands, runs = len(self.commands), len(self.runs)
        self._position = loop_position
        while (len(self.runs) == runs and self.time < 2 * self.length - self.loop
               and any(stream.is_playing and _is_for_drums(stream) for stream in self._streams.values())):
            self._run_next()
        del self.commands[commands:], self.runs[runs:]

    def _run_next(self) -> None:
        self._position += self._execute(self._data[self._position], self._position + 1)

    def _execute(self, code: int, start: int) -> int:
        """Do what a command says and return its size. `start` is where the bytes after its code are."""
        data = self._data
        if code in SAMPLES_AND_WAITS:
            self._play_next_sample()
            self._wait(code - SAMPLES_AND_WAITS.start)
            return 1
        if code in SHORT_WAITS:
            self._wait(code - SHORT_WAITS.start + 1)
            return 1
        if code in STREAM_SIZES:
            self._control_stream(code, start)
            return STREAM_SIZES[code]
        match code:
            case _Code.FM_PORT_0 | _Code.FM_PORT_1:
                self._write_fm(code - _Code.FM_PORT_0, data[start], data[start + 1])
                return 3
            case _Code.SQUARE:
                self._write_square(data[start])
                return 2
            case _Code.WAIT:
                self._wait(struct.unpack_from("<H", data, start)[0])
                return 3
            case _Code.WAIT_FRAME:
                self._wait(FRAME)
                return 1
            case _Code.WAIT_PAL_FRAME:
                self._wait(PAL_FRAME)
                return 1
            case _Code.JUMP_TO_SAMPLE:
                self._next_sample, self._jumped = _uint32(data, start), True
                return 5
            case _Code.SAMPLES:
                # The size's highest bit is for which of two chips it is.
                return self._add_samples(data[start + 1], start + 6, _uint32(data, start + 2) & 0x7FFFFFFF)
        if code in UNSUPPORTED:
            raise self._unsupported(UNSUPPORTED[code])
        if code not in OTHER_SIZES:
            raise ValueError(f"unknown VGM command {code:#x} at {start - 1:#x}")
        return OTHER_SIZES[code]

    def _unsupported(self, what: str) -> ValueError:
        return ValueError(f"the song uses {what} at {self.time / RATE:.2f} s, which isn't supported")

    def _wait(self, steps: int) -> None:
        """Let time pass while the streams play."""
        until = self.time + steps
        for time, number, place in sorted((time, number, place) for number, stream in self._streams.items()
                                          for time, place in stream.play_until(until)):
            self.time = time
            self._play_from(self._streams[number], place)
        self.time = until

    def _add_samples(self, kind: int, start: int, count: int) -> int:
        """Keep the samples that a command holds if a chip plays them, and return the command's size."""
        block = self._data[start:start + count]
        if kind == UNPACKING_TABLE:
            self._tables.add(block)
        elif kind in STORED_SAMPLES:
            self._banks[kind].add(block)
        elif kind - PACKED in STORED_SAMPLES:
            self._banks[kind - PACKED].add(self._tables.unpack(block))
        return 7 + count

    def _write_fm(self, port: int, register: int, value: int) -> None:
        self.commands.append(Command(self.time, port, register, value))
        if port == 0 and register == ym2612.DAC_ON:
            self._drums_on = bool(value & 0x80)

    def _write_square(self, value: int) -> None:
        """A byte picks a register and sets its low 4 bits, or it sets the other 6 bits of a square wave's pitch."""
        registers = self._square_registers
        if value & 0x80:
            self._square_register = value >> 4 & 7
        number = self._square_register
        if not sn76489.is_square_pitch(number):
            registers[number] = value & 15
        elif value & 0x80:
            registers[number] = registers[number] & 0x3F0 | value & 15
        else:
            registers[number] = (value & 0x3F) << 4 | registers[number] & 15
        self.commands.append(Command(self.time, SQUARE, number, registers[number]))

    def _control_stream(self, code: int, start: int) -> None:
        """Set up, start or stop a stream."""
        data, number = self._data, self._data[start]
        if number == ALL_STREAMS:
            for stream in self._streams.values() if code == _Code.STOP_STREAM else ():
                stream.stop()
            return
        stream = self._streams[number]
        match code:
            case _Code.SET_UP_STREAM:
                stream.chip, stream.port, stream.register = data[start + 1:start + 4]
                is_pitch = stream.chip == SQUARE_CHIP and sn76489.is_square_pitch(stream.register >> 4 & 7)
                stream.size = 2 if is_pitch else 1
            case _Code.SET_STREAM_BANK:
                stream.set_bank(*data[start + 1:start + 4])
            case _Code.SET_STREAM_SPEED:
                stream.set_speed(self.time, _uint32(data, start + 1))
            case _Code.START_STREAM:
                place, mode, length = struct.unpack_from("<IBI", data, start + 1)
                self._start_stream(stream, place, length, mode)
            case _Code.STOP_STREAM:
                stream.stop()
            case _Code.START_STREAM_OF_BLOCK:
                block, flags = struct.unpack_from("<HB", data, start + 1)
                blocks = self._banks[stream.bank].blocks
                if block < len(blocks):
                    mode = LengthIn.BYTES | flags & BACKWARDS | (REPEATS if flags & 1 else 0)
                    self._start_stream(stream, blocks[block].start, len(blocks[block]), mode)

    def _start_stream(self, stream: Stream, place: int, length: int, mode: int) -> None:
        if stream.chip in UNSUPPORTED_CHIPS:
            raise self._unsupported(UNSUPPORTED_CHIPS[stream.chip])
        stream.start(self.time, place, length, mode, self._banks[stream.bank])
        self._jumped |= _is_for_drums(stream)

    def _play_from(self, stream: Stream, place: int) -> None:
        """Send a stream's sample to its chip, if that's in a Genesis."""
        sample = self._banks[stream.bank].samples[place:place + stream.size]
        if len(sample) < stream.size:
            return
        if _is_for_drums(stream):
            self._play_sample(sample[0], place, stream.turn)
        elif stream.chip == FM_CHIP:
            self._write_fm(stream.port, stream.register, sample[0])
        elif stream.chip == SQUARE_CHIP:
            value = int.from_bytes(sample, "little")
            self._write_square(0x80 | stream.register & 0xF0 | value & 15)
            if stream.size == 2:
                self._write_square(value >> 4 & 0x3F)

    def _play_next_sample(self) -> None:
        samples = self._banks[DRUM_SAMPLES].samples
        if self._next_sample < len(samples):
            self._play_sample(samples[self._next_sample], self._next_sample)
        self._next_sample += 1

    def _play_sample(self, value: int, place: int, turn: int | None = None) -> None:
        self.commands.append(Command(self.time, SAMPLE, 0, value))
        if self._drums_on:
            # Files only jump if the next drum isn't right behind the last, so a pause starts a new one too.
            if self._jumped or self.time - self.runs[-1].end > UNHEARD:
                self.runs.append(Run(place, [], bytearray(), turn))
                self._jumped = False
            self.runs[-1].times.append(self.time)
            self.runs[-1].samples.append(value)


def _is_for_drums(stream: Stream) -> bool:
    return (stream.chip, stream.port, stream.register) == (FM_CHIP, 0, ym2612.DAC)
