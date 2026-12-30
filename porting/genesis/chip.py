"""Play logs and single notes on an emulated Genesis (libgme, which worker.js loads)."""

from __future__ import annotations

import struct
from dataclasses import replace
from functools import lru_cache

import gme
import numpy as np
import scipy.signal as ss
from pyodide.ffi import to_js

from porting.genesis import vgm
from porting.genesis.notes import CARRIERS, OPERATORS, Note, frequency
from porting.genesis.vgm import Log

RATE = 32000  # same as the SNES
SPEED = 1.0004878  # libgme plays this much too slow (measured)
SQUARE_CLOCK = 3579545  # Hz


def render(log: Log) -> np.ndarray:
    """Render a log in mono."""
    stereo = np.asarray(gme.render(to_js(_file(log)), vgm.RATE, log.length).to_py(), float).reshape(-1, 2)
    mono = stereo.sum(1) / 2 ** 0.5 / 32768  # mixed like ffmpeg does, which DRUM_LEVEL was measured with
    return ss.resample_poly(mono, RATE // 100, vgm.RATE // 100)


def render_loop(log: Log) -> np.ndarray:
    """Render the song from the second loop on."""
    period = log.length - log.loop
    seam = round(log.loop / vgm.RATE * RATE), round(period / vgm.RATE * RATE)
    wave = render(log)
    # The start is in the log twice. Use the second, where the end of the song still rings.
    return np.concatenate([wave[seam[1]:seam[1] + seam[0]], wave[seam[0]:seam[1]]])


def render_note(note: Note, held: float, seconds: float) -> np.ndarray:
    """Render a note's first pitch, held for `held` seconds."""
    patch = note.patch
    number = round(note.hz / frequency(1, note.octave))
    writes = [(vgm.LFO, note.lfo), (vgm.SPECIAL, 0), (vgm.DAC_ON, 0), (vgm.KEY, 0)]
    for i, (offset, settings) in enumerate(zip(OPERATORS, patch.operators)):
        for row, value in zip(range(0x30, 0xA0, 0x10), settings):
            loud = row == 0x40 and i in CARRIERS[patch.algorithm]
            writes.append((row + offset, value + note.level if loud else value))
    writes += [(0xB0, patch.feedback << 3 | patch.algorithm), (0xB4, 0xC0 | patch.tremolo << 4 | patch.vibrato),
               (0xA4, note.octave << 3 | number >> 8), (0xA0, number & 255), (vgm.KEY, 0xF0)]
    commands = [(0, 0, *write) for write in writes] + [(round(held * vgm.RATE), 0, vgm.KEY, 0)]
    return render(Log(tuple(commands), round(seconds * vgm.RATE)))


def rings(note: Note) -> bool:
    """Whether you hear a note that is let go right away.

    Games also make very short clicks when setting up a voice. Those don't count.
    """
    return _rings(replace(note, voice=0, start=0, end=note.end - note.start, pitches=((0, note.hz),)))


@lru_cache(maxsize=None)
def _rings(note: Note) -> bool:
    wave, held = abs(render_note(note, note.end / vgm.RATE, 0.1)), abs(render_note(note, 0.1, 0.1))
    return wave[round(0.012 * RATE):].max() > 0.03 * held.max()


def _file(log: Log) -> bytes:
    """Build a VGM file."""
    body, time = bytearray(), 0
    for when, port, register, value in (*log.commands, (log.length, None, 0, 0)):
        when = round(when / SPEED)
        while (wait := min(when - time, 65535)) > 0:
            body += struct.pack("<BH", 0x61, wait)
            time += wait
        if port is not None:
            body += bytes((0x52, vgm.DAC, value) if port == vgm.SAMPLE else (0x52 + port, register, value))
    header = bytearray(0x40)
    header[:4] = b"Vgm "
    for at, value in ((0x04, 0x40 + len(body) + 1 - 4), (0x08, 0x150), (0x0C, SQUARE_CLOCK), (0x18, time),
                      (0x2C, vgm.CLOCK), (0x34, 0x0C)):
        struct.pack_into("<I", header, at, value)
    return bytes(header) + bytes(body) + b"\x66"
