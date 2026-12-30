"""Build small VGM files."""

import struct

from gen2smw.reading import vgm, ym2612

HEADER_SIZE = 0x40


def vgm_file(commands: bytes, clock: int = ym2612.CLOCK, loop: int | None = None) -> bytes:
    """`loop` is the command that the end jumps back to, in bytes."""
    header = bytearray(HEADER_SIZE)
    header[:4] = b"Vgm "
    fields = {0x08: 0x150, 0x2C: clock, 0x34: HEADER_SIZE - 0x34}
    if loop is not None:
        fields[0x1C] = HEADER_SIZE - 0x1C + loop
    for field, value in fields.items():
        struct.pack_into("<I", header, field, value)
    return bytes(header) + commands + b"\x66"


def fm(register: int, value: int) -> bytes:
    """Set a register of the FM chip."""
    return bytes((0x52, register, value))


def wait(seconds: float) -> bytes:
    return b"\x61" + struct.pack("<H", round(seconds * vgm.RATE))


def drum_samples(samples: bytes) -> bytes:
    return b"\x67\x66\x00" + struct.pack("<I", len(samples)) + samples


def drum_hit(count: int, start: int = 0, steps: int = 5) -> bytes:
    """Play `count` drum samples, one every few steps."""
    return b"\xe0" + struct.pack("<I", start) + bytes((0x80 + steps,)) * count


SPEAKERS_ON = fm(0xB4, 0xC0)
DRUMS_ON = fm(0x2B, 0x80)
A4 = fm(0xA4, 0x24) + fm(0xA0, 0x3B)
A5 = fm(0xA4, 0x2C) + fm(0xA0, 0x3B)
KEY_ON = fm(0x28, 0xF0)
KEY_OFF = fm(0x28, 0x00)
