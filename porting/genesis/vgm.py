"""Read VGM files: a log of everything a Genesis game sends to its sound chips."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass

RATE = 44100  # VGM time steps per second
CLOCK = 7670453  # Hz, NTSC consoles
FRAME = 735  # 1/60 s; the game only updates the music once per frame
UNHEARD = 220  # 5 ms: anything replaced or paused this briefly can't be heard

LFO, SPECIAL, KEY, DAC, DAC_ON = 0x22, 0x27, 0x28, 0x2A, 0x2B  # YM2612 registers
SAMPLE = 2  # stands in for the port number of a drum sample; the chip's own are 0 and 1


@dataclass(frozen=True)
class Run:
    """Drum samples played back to back."""

    start: int
    end: int
    position: int  # index into Log.samples
    count: int


@dataclass(frozen=True)
class Log:
    """A VGM file. Times are in steps of 1/RATE seconds."""

    commands: tuple[tuple[int, int, int, int], ...]  # time, port, register, value
    length: int
    loop: int | None = None  # where the end jumps back to
    runs: tuple[Run, ...] = ()
    samples: bytes = b""
    title: str = ""
    game: str = ""
    author: str = ""


def read(data: bytes) -> Log:
    """Read a .vgm or .vgz file. Raises ValueError for anything we can't port."""
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    if not data.startswith(b"Vgm "):
        raise ValueError("this is not a VGM file")

    def word(at: int) -> int:
        return struct.unpack_from("<I", data, at)[0]

    def pointer(field: int) -> int | None:
        return field + word(field) if word(field) else None

    clock = word(0x2C if word(0x08) >= 0x110 else 0x10)  # older files have one field for all FM chips
    if abs(clock / CLOCK - 1) > 1e-4:
        raise ValueError(f"the FM chip runs at {clock} Hz, not {CLOCK}: only NTSC songs are supported")

    at, loop_at = pointer(0x34) or 0x40, pointer(0x1C)
    time, loop = 0, None
    commands, samples = [], b""
    runs: list[list[int]] = []
    position, moved = 0, True  # next drum sample, and whether the file just jumped to it
    drums_on = False
    square_volume = False  # whether the next square-wave data is a volume
    while True:
        if at == loop_at:
            loop = time
        match data[at]:
            case 0x66:
                break
            case 0x67:
                size = word(at + 3)
                samples += data[at + 7:at + 7 + size]
                at += 7 + size
            case 0x52 | 0x53 as port:
                register, value = data[at + 1], data[at + 2]
                commands.append((time, port & 1, register, value))
                if port == 0x52 and register == DAC_ON:
                    drums_on = bool(value & 0x80)
                at += 3
            case 0x50:
                value = data[at + 1]
                if value & 0x80:
                    square_volume = bool(value & 0x10)
                if square_volume and value & 15 != 15:
                    raise ValueError(f"the square-wave chip plays at {time / RATE:.2f} s, which isn't supported")
                at += 2
            case 0x61:
                time += struct.unpack_from("<H", data, at + 1)[0]
                at += 3
            case 0x62 | 0x63 as frame:
                time += 735 if frame == 0x62 else 882
                at += 1
            case wait if 0x70 <= wait < 0x80:
                time += wait - 0x6F
                at += 1
            case sample if 0x80 <= sample < 0x90:
                commands.append((time, SAMPLE, 0, samples[position]))
                # Files only jump if the next drum isn't right behind the last, so a pause starts a new one too.
                if drums_on:
                    if moved or time - runs[-1][1] > UNHEARD:
                        runs.append([time, time, position, 0])
                        moved = False
                    runs[-1][1] = time
                    runs[-1][3] = position - runs[-1][2] + 1  # with any bytes muted on the way
                position += 1
                time += sample - 0x80
                at += 1
            case 0xE0:
                position, moved = word(at + 1), True
                at += 5
            case other:
                raise ValueError(f"unknown VGM command {other:#x} at {at:#x}")
    return Log(tuple(commands), time, loop, tuple(Run(*run) for run in runs), samples, *_tags(data, pointer(0x14)))


def _tags(data: bytes, at: int | None) -> tuple[str, str, str]:
    """Title, game and author."""
    if at is None:
        return "", "", ""
    size = struct.unpack_from("<I", data, at + 8)[0]
    fields = data[at + 12:at + 12 + size].decode("utf-16-le").split("\0")
    return fields[0], fields[2], fields[6]
